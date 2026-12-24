import torch
import torch.nn as nn
import triton
import triton.language as tl


# ===========================================================================
# Small/tall GEMM (+bias [+softplus]) WITHOUT tl.dot, valid for arbitrary
# (incl. very small) M / N / K.  Each program computes a (BM x BN) tile of
#   C[m, n] = sum_k A[m, k] * W[n, k] + bias[n]   (optionally softplus(...))
# by reducing K in BK chunks via a bounded (BM x BK x BN) broadcast product
# and tl.sum over the K axis.  Exact fp32 FMA accumulation (no TF32 / tl.dot).
#   A : (M, K) fp32 contiguous   (activation)
#   W : (N, K) fp32 contiguous   (nn.Linear.weight row-major; row n = out feat n)
#   B : (N,)   fp32 contiguous   (bias)
#   C : (M, N) fp32 contiguous
# ===========================================================================
@triton.jit
def _gemm_tile_kernel(
    A, W, BIAS, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SOFTPLUS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mmask = offs_m < M
    nmask = offs_n < N

    a_base = A + offs_m[:, None] * K            # (BM, 1)
    w_base = W + offs_n[None, :] * K            # (1, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    nchunk = tl.cdiv(K, BK)
    for kc in tl.range(0, nchunk):
        offs_kc = kc * BK + tl.arange(0, BK)
        kmask = offs_kc < K
        a_chunk = tl.load(a_base + offs_kc[None, :],
                          mask=(mmask[:, None] & kmask[None, :]), other=0.0)   # (BM, BK)
        w_chunk = tl.load(w_base + offs_kc[:, None],
                          mask=(kmask[:, None] & nmask[None, :]), other=0.0)   # (BK, BN)
        prod = a_chunk[:, :, None] * w_chunk[None, :, :]                        # (BM, BK, BN)
        acc += tl.sum(prod, 1)                                                  # (BM, BN)

    bias = tl.load(BIAS + offs_n, mask=nmask, other=0.0)
    acc += bias[None, :]

    if SOFTPLUS:
        acc = tl.where(acc > 20.0, acc, tl.log(1.0 + tl.exp(acc)))

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=(mmask[:, None] & nmask[None, :]))


def _cdiv(a, b):
    return (a + b - 1) // b


def _pow2(v):
    v = int(v)
    p = 1
    while p < v:
        p <<= 1
    return p


def _fit(M, N, BK, budget=4096):
    """BN=pow2(N), BM=pow2(M) shrunk so BM*BK*BN <= budget floats (regs)."""
    BN = _pow2(N)
    BK = int(BK)
    BM = _pow2(M)
    while BM > 1 and BM * BK * BN > budget:
        BM //= 2
    return BM, BN


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.lin1 = nn.Linear(input_size, hidden_size)
        self.lin2 = nn.Linear(hidden_size, output_size)
        self.in_features = int(input_size)
        self.hid_features = int(hidden_size)
        self.out_features = int(output_size)

    def forward(self, x):
        src = x
        x = src.float().contiguous()
        w1 = self.lin1.weight.float().contiguous()      # (N1=hid, K1=in)
        b1 = self.lin1.bias.float().contiguous()         # (N1,)
        w2 = self.lin2.weight.float().contiguous()       # (N2=out, K2=hid)
        b2 = self.lin2.bias.float().contiguous()         # (N2,)

        M = int(x.shape[0])
        K1 = self.in_features
        N1 = self.hid_features
        K2 = self.hid_features
        N2 = self.out_features

        # ---- stage 1: h = softplus(x @ w1^T + b1)   -> (M, N1)
        h = torch.empty((M, N1), device=x.device, dtype=torch.float32)
        bk1 = max(1, min(16, _pow2(K1)))
        bm1, bn1 = _fit(M, N1, bk1)
        _gemm_tile_kernel[(_cdiv(M, bm1), _cdiv(N1, bn1))](
            x, w1, b1, h, M, N1, K1,
            BM=bm1, BN=bn1, BK=bk1, SOFTPLUS=True,
        )

        # ---- stage 2: out = h @ w2^T + b2           -> (M, N2)
        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)
        bk2 = 16
        bm2, bn2 = _fit(M, N2, bk2)
        _gemm_tile_kernel[(_cdiv(M, bm2), _cdiv(N2, bn2))](
            h, w2, b2, out, M, N2, K2,
            BM=bm2, BN=bn2, BK=bk2, SOFTPLUS=False,
        )

        return out.to(src.dtype)
