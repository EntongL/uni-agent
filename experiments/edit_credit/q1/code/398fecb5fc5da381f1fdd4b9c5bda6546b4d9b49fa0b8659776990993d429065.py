import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_floor_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_idx = tl.program_id(0)
    block_start = block_idx * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    xf = tl.floor(x)
    y = tl.erf(xf)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _erf_floor_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
