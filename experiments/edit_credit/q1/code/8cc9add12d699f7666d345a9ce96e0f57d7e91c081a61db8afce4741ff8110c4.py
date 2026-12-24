import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_square_kernel(X, OUT, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    xr = tl.maximum(x, 0.0)
    res = xr * xr
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _relu_square_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
