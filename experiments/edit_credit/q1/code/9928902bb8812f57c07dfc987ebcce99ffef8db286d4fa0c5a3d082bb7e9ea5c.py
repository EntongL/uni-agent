import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_tan_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    x = tl.abs(x)
    s = tl.sin(x)
    c = tl.cos(x)
    x = s / c
    tl.store(OUT + block_off, x, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _abs_tan_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
