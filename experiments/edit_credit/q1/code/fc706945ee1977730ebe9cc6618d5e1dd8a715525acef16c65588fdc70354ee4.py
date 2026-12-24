import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(X, W, B, Y,
                              N: tl.constexpr,
                              BLOCK_M: tl.constexpr):
    # N is a compile-time constexpr (== in_features == out_features).
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, N)

    x_ptrs = X + offs_m[:, None] * N + offs_k[None, :]
    a = tl.load(x_ptrs)  # (BLOCK_M, N)

    # W is stored row-major (out, in) == (N, N). Load the full weight (N, N)
    # into registers and transpose in-register (no K-strided pointer math).
    w_ptrs = W + offs_n[:, None] * N + offs_n[None, :]
    w = tl.load(w_ptrs)  # (N, N) rows=out, cols=in
    wt = tl.trans(w)     # (in, out)

    acc = tl.sum(a[:, :, None] * wt[None, :, :], axis=1)  # (BLOCK_M, out)

    bias = tl.load(B + offs_n).to(acc.dtype)
    z = acc + bias[None, :]

    silu = z * tl.sigmoid(z)
    y = tl.exp(silu) - 1.0

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        N = self.in_features
        M = x.shape[0]
        x = x.contiguous()
        W = self.linear.weight  # (N, N) (out, in)
        b = self.linear.bias
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 8
        grid = (triton.cdiv(M, BLOCK_M),)
        _silu_linear_expm1_kernel[grid](
            x, W, b, y,
            N=N, BLOCK_M=BLOCK_M,
        )
        return y
