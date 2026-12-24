import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W, B, Bias, Out,
                  divisor,
                  M, K, N,
                  BLOCK_M: tl.constexpr,
                  BLOCK_N: tl.constexpr,
                  BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        xk = tl.load(X + offs_m[:, None] * K + offs_k[None, :])
        xr = xk - tl.floor(xk / divisor) * divisor
        xr = tl.where(xr < 0, xr + divisor, xr)
        wk = tl.load(W + offs_n[None, :] * K + offs_k[:, None])
        acc += tl.dot(xr, wk)

    bias_lin = tl.load(B + offs_n)
    acc += bias_lin[None, :]

    sig = tl.sigmoid(acc)

    bias = tl.load(Bias + offs_n)
    out = sig + bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, divisor, in_features, out_features, bias_shape):
        super().__init__()
        self.divisor = divisor
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            self.divisor, M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
