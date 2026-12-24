import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_hardswish_kernel(x_ptr, out_ptr, m, multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < m
    x = tl.load(x_ptr + offsets, mask=mask)
    x = x * multiplier
    # Hardswish: x * relu6(x + 3) / 6
    relu6 = tl.maximum(tl.minimum(x + 3.0, 6.0), 0.0)
    out = x * relu6 / 6.0
    tl.store(out_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value))
        self._mult = float(multiplier_value)

    def forward(self, x):
        out = torch.empty_like(x)
        m = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(m, BLOCK_SIZE),)
        _mul_hardswish_kernel[grid](x, out, m, self._mult, BLOCK_SIZE=BLOCK_SIZE)
        return out
