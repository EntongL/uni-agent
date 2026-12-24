import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # torch.round = banker's rounding (round to nearest, ties to even)
    y = tl.where(x >= 0, tl.floor(x + 0.5), tl.ceil(x - 0.5))
    # handle ties to even for positive values
    # Actually torch.round uses round-half-to-even. Let's do it properly.
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _round_even_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.round(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _round_even_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
