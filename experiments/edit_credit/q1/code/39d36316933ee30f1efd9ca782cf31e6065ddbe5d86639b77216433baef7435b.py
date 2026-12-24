import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_div_max_kernel(x_ptr, self_x_ptr, y_ptr, scalar, out_ptr,
                        n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements

    x = tl.load(x_ptr + block_index, mask=block_mask)
    self_x = tl.load(self_x_ptr + block_index, mask=block_mask)
    y = tl.load(y_ptr + block_index, mask=block_mask)

    xm = tl.maximum(x, self_x)
    yd = y / scalar
    res = tl.maximum(xm, yd)
    tl.store(out_ptr + block_index, res, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, x_shape, y_shape, scalar):
        super().__init__()
        self.scalar = scalar
        self.x = nn.Parameter(torch.randn(x_shape))
        self.y = nn.Parameter(torch.randn(y_shape))

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _max_div_max_kernel[grid](x, self.x, y, self.scalar, out, n_elements,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out
