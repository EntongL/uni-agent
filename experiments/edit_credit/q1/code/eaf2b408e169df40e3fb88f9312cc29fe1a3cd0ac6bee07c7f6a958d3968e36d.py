import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sin_flat_kernel(X_ptr, Y_ptr, Out_ptr,
                              size_x, size_y,
                              BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = size_x * size_y
    mask = offs < total

    i = offs // size_y  # row index
    j = offs % size_y   # col index

    x_vals = tl.load(X_ptr + i, mask=mask, other=0.0)
    y_vals = tl.load(Y_ptr + j, mask=mask, other=0.0)

    result = tl.sin(x_vals) + tl.sin(y_vals)

    tl.store(Out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        size_x = x.shape[0]
        size_y = y.shape[0]
        out = torch.empty((size_x, size_y), dtype=x.dtype, device=x.device)
        total = size_x * size_y

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _meshgrid_sin_flat_kernel[grid](x, y, out, size_x, size_y,
                                        BLOCK_SIZE=BLOCK_SIZE)
        return out
