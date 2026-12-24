import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sinc_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(X + block_index, mask=block_mask)
    pi = 3.14159265358979323846
    xp = pi * x
    # sinc(x) = sin(pi*x)/(pi*x), with sinc(0)=1
    sinc_safe_div_ok = x != 0
    sx = tl.where(sinc_safe_div_ok, tl.sin(xp) / xp, 1.0)
    y = tl.minimum(x, sx)
    tl.store(Y + block_index, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_sinc_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
