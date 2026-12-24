import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_sign_kernel(X, Out, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    xr = tl.maximum(x, 0.0)
    # sign of a non-negative value: 1 where strictly positive, 0 at zero
    s = tl.where(xr > 0.0, xr, 0.0)
    tl.store(Out + offs, s, mask=mask)


def _grid_for(n, block):
    return ((n + block - 1) // block,)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        if numel == 0:
            return out
        BLOCK_SIZE = 256
        grid = _grid_for(numel, BLOCK_SIZE)
        _relu_sign_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
