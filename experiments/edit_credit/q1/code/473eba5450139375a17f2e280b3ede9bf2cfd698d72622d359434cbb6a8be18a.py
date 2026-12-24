import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_clamp_min_kernel(X, Y, MIN_VALUE, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(X + block_index, mask=block_mask)
    y = tl.rsqrt(x)
    y = tl.maximum(y, MIN_VALUE)
    tl.store(Y + block_index, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, min_value: float):
        super().__init__()
        self.min_value = min_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_clamp_min_kernel[grid](x, y, self.min_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
