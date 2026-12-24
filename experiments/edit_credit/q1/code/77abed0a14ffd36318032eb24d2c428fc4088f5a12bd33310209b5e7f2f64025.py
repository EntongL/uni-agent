import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_hardswish_kernel(X, Y, MULT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    m = tl.load(MULT)
    x = tl.load(X + offs, mask=mask)
    xm = x * m
    hs = xm * tl.maximum(0.0, tl.minimum(1.0, xm + 3.0)) / 6.0
    tl.store(Y + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value))

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _mul_hardswish_kernel[grid](x, y, self.multiplier, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
