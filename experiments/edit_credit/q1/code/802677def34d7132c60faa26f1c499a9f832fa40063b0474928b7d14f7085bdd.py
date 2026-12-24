import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_clamp_min_kernel(X, Y, min_value, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    xr = tl.rsqrt(x)
    xr = tl.maximum(xr, min_value)
    tl.store(Y + block_off, xr, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, min_value: float):
        super().__init__()
        self.min_value = min_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 512
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_clamp_min_kernel[grid](x, y, self.min_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
