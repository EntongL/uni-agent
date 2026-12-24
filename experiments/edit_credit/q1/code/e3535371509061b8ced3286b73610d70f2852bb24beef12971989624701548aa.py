import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_ceil_kernel(X, Y, total_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    # isneginf: element is exactly negative infinity
    isneginf = tl.full((BLOCK_SIZE,), float("-inf"), dtype=x.dtype) == x
    # ceil(isneginf_float) -> 1.0 where isneginf else 0.0
    y = tl.where(isneginf, 1.0, 0.0)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _isneginf_ceil_kernel[grid](x, y, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
