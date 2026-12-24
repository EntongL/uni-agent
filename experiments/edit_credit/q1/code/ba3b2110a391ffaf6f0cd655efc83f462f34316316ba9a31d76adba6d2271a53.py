import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_meshgrid_kernel(x, y, out,
                              size_x, size_y,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)  # index along y (size_y)
    y_val = tl.load(y + row)
    base = tl.arange(0, BLOCK_SIZE)
    offs_col = base  # index along x (size_x)
    mask = offs_col < size_x
    x_val = tl.load(x + offs_col, mask=mask)
    grid_val = x_val + y_val
    # softplus(z) = log(1 + exp(z))
    sp = tl.math.log1p(tl.exp(grid_val))
    tl.store(out + row * size_x + offs_col, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        size_x = x.shape[0]
        size_y = y.shape[0]
        out = torch.empty((size_y, size_x), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_pow2(size_x)
        _softplus_meshgrid_kernel[(size_y,)](x, y, out, size_x, size_y,
                                             BLOCK_SIZE=BLOCK_SIZE)
        return out
