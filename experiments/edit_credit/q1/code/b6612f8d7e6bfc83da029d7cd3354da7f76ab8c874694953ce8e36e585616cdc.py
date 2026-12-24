import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_mul_kernel(X, Out, m, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x * m
    t = y + 3.0
    t = tl.minimum(tl.maximum(t, 0.0), 6.0)
    out = y * t / 6.0
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value))

    def forward(self, x):
        m = float(self.multiplier.item())
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _hardswish_mul_kernel[grid](x, out, m, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
