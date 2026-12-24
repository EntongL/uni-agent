import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_kernel(X, OUT, MN, MX, total_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.maximum(x, MN)          # clamp min
    x = tl.minimum(x, MX)          # clamp max
    x = tl.minimum(x, MX)          # torch.minimum(x, max_value)
    tl.store(OUT + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_value, max_value):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _clamp_min_kernel[grid](
            x, out,
            self.min_value, self.max_value,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
