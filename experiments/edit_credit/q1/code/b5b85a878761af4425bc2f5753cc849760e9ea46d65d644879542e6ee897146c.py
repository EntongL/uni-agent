import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bias_relu_kernel(
    x_ptr,
    bias_ptr,
    out_ptr,
    M,            # number of rows
    N,            # number of columns (== bias size)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row0 = tl.program_id(0) * BLOCK_M
    col0 = tl.program_id(1) * BLOCK_N

    rm = row0 + tl.arange(0, BLOCK_M)
    rn = col0 + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N
    mask = mask_m[:, None] & mask_n[None, :]

    offs = rm[:, None] * N + rn[None, :]
    x = tl.load(x_ptr + offs, mask=mask)

    b_off = rn  # bias is 1D over columns
    bias = tl.load(bias_ptr + b_off, mask=mask_n)

    y = x + bias[None, :]
    y = tl.maximum(y, 0.0)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bias_relu_kernel[grid](x, self.bias, out, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
