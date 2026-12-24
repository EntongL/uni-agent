import torch
import torch.nn as nn
import triton
import triton.language as tl


# =============================================================================
# Operator reproduced from reference.py :
#   x1p = Linear1(x1)            # (B, K1) -> (B, O)
#   x2p = Linear2(x2)            # (B, K2) -> (B, O)
#   x   = einsum("bi,bj->bij", x1p, x2p)   # (B, O, O)  outer product per batch
#   x   = relu(x)
# Decomposed into three real tl.load/tl.store Triton kernels:
#   _k_gemm_linear_bias : two independent GEMM+bias projections (launched twice)
#   _k_batch_outer_relu : batched outer product fused with ReLU (final output)
# =============================================================================


# ---------------------------------------------------------------------------
# Y[m, n] = sum_k X[m, k] * W[n, k] + bias[n]      (torch.nn.functional.linear)
#   X : (M, K) row-major ; W : (N, K) row-major (Linear weight) ; bias : (N,)
#   Y : (M, N) row-major
# tile = (BM x BN) of Y, reduction over K in BK steps via tl.dot.
# ---------------------------------------------------------------------------
@triton.jit
def _k_gemm_linear_bias(Xp, Wp, Bp, Yp,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_ok = offs_m < M
    n_ok = offs_n < N

    acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
    for _k in range(0, K, BK):
        kcol = offs_k + _k
        k_ok = kcol < K
        a = tl.load(Xp + offs_m[:, None] * K + kcol[None, :],
                    mask=m_ok[:, None] & k_ok[None, :], other=0.0)      # (BM, BK)
        wt = tl.load(Wp + offs_n[None, :] * K + kcol[:, None],
                     mask=n_ok[None, :] & k_ok[:, None], other=0.0)     # (BK, BN)
        acc = tl.dot(a, wt, acc)

    bias = tl.load(Bp + offs_n, mask=n_ok, other=0.0)
    acc += bias[None, :]
    tl.store(Yp + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_ok[:, None] & n_ok[None, :])


# ---------------------------------------------------------------------------
# OUT[b, i, j] = relu( P1[b, i] * P2[b, j] )
#   P1 : (B, I) row-major ; P2 : (B, J) row-major ; OUT : (B, I, J) row-major
# Each program owns one (BI x BJ) slice of OUT for a fixed batch row b and
# streams the two 1-D projected rows through registers, forms the outer
# product, applies ReLU, and stores the tile.
# ---------------------------------------------------------------------------
@triton.jit
def _k_batch_outer_relu(P1p, P2p, Op,
                        B, I, J,
                        BI: tl.constexpr, BJ: tl.constexpr):
    pb = tl.program_id(0)
    pi = tl.program_id(1)
    pj = tl.program_id(2)

    offs_i = pi * BI + tl.arange(0, BI)
    offs_j = pj * BJ + tl.arange(0, BJ)
    i_ok = offs_i < I
    j_ok = offs_j < J

    row1 = tl.load(P1p + pb * I + offs_i, mask=i_ok, other=0.0)   # (BI,)
    row2 = tl.load(P2p + pb * J + offs_j, mask=j_ok, other=0.0)   # (BJ,)

    tile = row1[:, None] * row2[None, :]                          # (BI, BJ)
    tile = tl.maximum(tile, 0.0)                                  # ReLU epilogue

    optr = Op + pb * (I * J) + offs_i[:, None] * J + offs_j[None, :]
    tl.store(optr, tile, mask=i_ok[:, None] & j_ok[None, :])


class ModelNew(nn.Module):
    def __init__(self, einsum_equation, in_features1, in_features2, out_features):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.in_features1 = in_features1
        self.in_features2 = in_features2
        self.out_features = out_features
        self.conv1 = nn.Linear(in_features1, out_features)
        self.conv2 = nn.Linear(in_features2, out_features)
        self.relu = nn.ReLU()

    def forward(self, x1, x2):
        dev = x1.device
        dt = x1.dtype
        B = x1.shape[0]

        c1w, c1b = self.conv1.weight, self.conv1.bias
        c2w, c2b = self.conv2.weight, self.conv2.bias
        K1, O1 = c1w.shape[1], c1w.shape[0]
        K2, O2 = c2w.shape[1], c2w.shape[0]

        P1 = torch.empty((B, O1), device=dev, dtype=dt)
        P2 = torch.empty((B, O2), device=dev, dtype=dt)
        OUT = torch.empty((B, O1, O2), device=dev, dtype=dt)

        # ---- projection GEMMs : tune tiles so M=128/O=1024/K=512 tile cleanly ----
        GBM, GBN, GBK = 64, 128, 64
        _k_gemm_linear_bias[(triton.cdiv(B, GBM), triton.cdiv(O1, GBN))](
            x1, c1w, c1b, P1, B, O1, K1, BM=GBM, BN=GBN, BK=GBK)
        _k_gemm_linear_bias[(triton.cdiv(B, GBM), triton.cdiv(O2, GBN))](
            x2, c2w, c2b, P2, B, O2, K2, BM=GBM, BN=GBN, BK=GBK)

        # ---- fused batched outer product + ReLU (writes the returned tensor) ----
        OBI, OBJ = 64, 64
        _k_batch_outer_relu[(B, triton.cdiv(O1, OBI), triton.cdiv(O2, OBJ))](
            P1, P2, OUT, B, O1, O2, BI=OBI, BJ=OBJ)

        return OUT
