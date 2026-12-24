import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    a = tl.abs(x)
    f = a - tl.floor(a)
    c = tl.floor(a + 0.5)
    is_half = (f == 0.5)
    is_odd = (tl.floor(a) % 2.0) == 1.0
    adjust = tl.logical_and(is_half, is_odd)
    c = tl.where(adjust, tl.floor(a), c)
    sgn = tl.where(x < 0, -1.0, 1.0)
    r = sgn * c
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        x = torch.clone(x)
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
