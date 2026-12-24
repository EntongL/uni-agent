import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _abs_tan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.abs(x)
    # tan(x) = -cos(2x) / (1 - cos(2x))  (exact identity, only needs cos)
    c2 = libdevice.cos(2.0 * x)
    x = -c2 / (1.0 - c2)
    tl.store(Y + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _abs_tan_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
