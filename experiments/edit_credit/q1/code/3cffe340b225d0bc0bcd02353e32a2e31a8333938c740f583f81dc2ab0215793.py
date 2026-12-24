import math

import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, numel, PI, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < numel
    x = tl.load(X + offs, mask=m, other=0.0)
    y = tl.load(Y + offs, mask=m, other=0.0)
    d = x - y
    acc = tl.sum(d * d)
    dist = tl.sqrt(acc)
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
        result = torch.empty((), device=x.device, dtype=torch.float32)
        _dist_sinc_kernel[(1,)](x, y, result, numel, math.pi, BLOCK_SIZE=numel)
        return result
