import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_maximum_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    xc = tl.math.ceil(x)
    # torch.maximum(xc, 0.5): result = where(xc > 0.5, xc, 0.5)
    res = tl.where(xc > 0.5, xc, 0.5)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _ceil_maximum_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
