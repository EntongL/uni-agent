import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_siglin(x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
                  M, K,
                  N: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr):
    """y[m, n] = (sigmoid(x) @ W^T)[m, n] + b[n] + bias[n]
               = sum_k sigmoid(x[m,k]) * W[n,k] + (b[n] + bias[n])

    x : (M, K) contiguous,  W : (N, K) row-major,  out : (M, N)
    """
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mask_m = rm < M
    rk = tl.arange(0, BK)

    # ---- fused sigmoid(x) tile : sig (BM, BK) ----
    a = tl.load(x_ptr + rm[:, None] * K + rk[None, :],
                mask=mask_m[:, None], other=0.0)
    sig = 1.0 / (1.0 + tl.exp(-a.to(tl.float32)))  # (BM, BK)

    for n in range(0, N):
        wn = tl.load(w_ptr + n * K + rk).to(tl.float32)      # (BK,)
        acc = tl.sum(sig * wn[None, :], axis=1)              # (BM,)
        bn = tl.load(b_ptr + n).to(tl.float32)               # scalar
        cn = tl.load(bias_ptr + n).to(tl.float32)            # scalar
        outv = acc + bn + cn                                 # (BM,)
        tl.store(out_ptr + rm * N + n, outv, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.linear.out_features
        K = self.linear.in_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        grid = (triton.cdiv(M, BM),)
        _fused_siglin[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, K,
            N=N, BK=64, BM=BM)
        return out
