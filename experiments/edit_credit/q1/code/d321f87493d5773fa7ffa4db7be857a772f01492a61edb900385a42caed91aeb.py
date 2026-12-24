import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_mul_kernel(x_ptr, m_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    m = tl.load(m_ptr)
    x = x * m
    # CANN/Ascend Hardswish: x * relu6(x + 3) / 6
    x = x * tl.clamp(x + 3.0, 0.0, 6.0) / 6.0
    tl.store(out_ptr + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 8192
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _hardswish_mul_kernel[grid](x, self.multiplier, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
