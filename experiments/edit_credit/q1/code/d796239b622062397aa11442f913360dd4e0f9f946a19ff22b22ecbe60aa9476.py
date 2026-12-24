import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_bias_kernel(x, bias, out,
                      M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_start = tl.program_id(0)
    col_start = tl.program_id(1)
    rows = row_start * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = col_start * BLOCK_N + tl.arange(0, BLOCK_N)
    x_ptrs = x + rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    x_val = tl.load(x_ptrs, mask=mask)
    y = tl.maximum(x_val, 0)
    bias_val = tl.load(bias + cols, mask=cols < N)
    y = y + bias_val[None, :]
    tl.store(out + rows[:, None] * N + cols[None, :], y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _relu_bias_kernel[grid](x, self.bias, out, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
