import math

import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, numel, PI, BLOCK_SIZE: tl.constexpr):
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
    pt = PI * dist
    safe = tl.where(dist == 0.0, 1.0, pt)
    val = tl.sin(pt) / safe
    val = tl.where(dist == 0.0, 1.0, val)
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
        result = torch.empty((), device=x.device, dtype=torch.float32)
        _dist_sinc_kernel[grid](x, y, result, numel, math.pi, BLOCK_SIZE=BLOCK_SIZE)
        return result
