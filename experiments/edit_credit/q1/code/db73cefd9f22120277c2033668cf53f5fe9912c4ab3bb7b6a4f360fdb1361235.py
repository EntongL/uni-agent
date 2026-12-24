import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice as ld


@triton.jit
def _erf_expm1_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    e = ld.erf(x)
    y = ld.expm1(e)
    tl.store(out_ptr + block_index, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _erf_expm1_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
