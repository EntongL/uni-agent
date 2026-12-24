import math

import torch
import triton
import triton.language as tl


@triton.jit
def _dist_kernel(X, Y, OUT, numel, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    base = 0
    while base < numel:
        m = offs < numel - base
        x = tl.load(X + base + offs, mask=m, other=0.0)
        y = tl.load(Y + base + offs, mask=m, other=0.0)
        d = x - y
        acc += d * d
        base += BLOCK_SIZE
    dist = tl.sqrt(tl.sum(acc))
    tl.store(OUT, dist)


@triton.jit
def _sinc_kernel(INDIST, OUT, PI):
    t = tl.load(INDIST)
    pt = PI * t
    safe = tl.where(t == 0.0, 1.0, pt)
    val = tl.sin(pt) / safe
    val = tl.where(t == 0.0, 1.0, val)
    tl.store(OUT, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        numel = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(max(numel, 1))
        grid = (1,)
        dist = torch.empty((), device=x.device, dtype=torch.float32)
        _dist_kernel[grid](x, y, dist, numel, BLOCK_SIZE=BLOCK_SIZE)
        result = torch.empty((), device=x.device, dtype=torch.float32)
        _sinc_kernel[grid](dist, result, math.pi)
        return result
