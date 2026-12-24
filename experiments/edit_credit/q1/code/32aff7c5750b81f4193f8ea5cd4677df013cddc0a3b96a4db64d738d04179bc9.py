import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_glu_kernel(
    X, Y, W, B, OUT,
    M,
    K: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Reference operator:
    #   z    = mm(x, y)            (M, K)   [x:(M,K), y:(K,K)]
    #   lin  = Linear(K, 2H)(z)    (M, 2H)  [W:(2H,K), B:(2H,)]
    #   out  = GLU(lin)            (M, H)   split 2H -> a,b (each H); a*sigmoid(b)
    #
    # Single fused kernel. Each program handles a (BM, BN) tile of the H GLU
    # output columns. We avoid holding a (BM, K) or (K, BN) register tile (which
    # overflows on this backend) by recomputing each (BM, BK) z-chunk on the fly
    # and immediately contracting it with the matching (BK, BN) W-chunk.
    #
    #   lin[m, j] = sum_k z[m, k] * W[j, k]
    #   z[m, k]   = sum_i x[m, i] * y[i, k]
    #   => lin[m, j] = sum_k (sum_i x[m, i] y[i, k]) W[j, k]
    #
    # Outer loop over k-chunks; inner loop over i-chunks builds z[:, k-chunk].
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_j = pid_j * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    offs_i = tl.arange(0, BK)

    acc_a = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    acc_b = tl.zeros((BM, BN), dtype=X.dtype.element_ty)

    for k0 in range(0, K, BK):
        # ---- build z[:, k0:k0+BK] = sum_i x[m, i] * y[i, k0+..] ----
        zc = tl.zeros((BM, BK), dtype=X.dtype.element_ty)
        for i0 in range(0, K, BK):
            # x[m, i0+..]  (BM, BK)
            xt = tl.load(X + offs_m[:, None] * K + (i0 + offs_i)[None, :])
            # y[i0+.., k0+..]  (BK, BK)
            yt = tl.load(Y + (i0 + offs_i)[:, None] * K + (k0 + offs_k)[None, :])
            zc = tl.dot(xt, yt, zc)

        # ---- contract z-chunk with W[j, k0+..] and W[j+H, k0+..] ----
        # wta[k, j] = W[j, k0+k] = W + (j)*K + (k0+k)   (BK, BN)
        wta = tl.load(W + (k0 + offs_k)[:, None] + offs_j[None, :] * K)
        wtb = tl.load(W + (k0 + offs_k)[:, None] + (offs_j[None, :] + H) * K)
        acc_a = tl.dot(zc, wta, acc_a)
        acc_b = tl.dot(zc, wtb, acc_b)

    ba = tl.load(B + offs_j)
    bb = tl.load(B + offs_j + H)
    acc_a = acc_a + ba[None, :]
    acc_b = acc_b + bb[None, :]

    out = acc_a * tl.sigmoid(acc_b)

    out_ptrs = OUT + offs_m[:, None] * H + offs_j[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)  # For GLU

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape          # K == input_size
        H = self.hidden_size     # GLU output width

        W = self.linear.weight   # (2H, K)
        B = self.linear.bias     # (2H,)

        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(H, BN))
        _mm_glu_kernel[grid](
            x, y, W, B, out,
            M,
            K=K,
            H=H,
            BM=BM, BN=BN, BK=BK,
        )
        return out
