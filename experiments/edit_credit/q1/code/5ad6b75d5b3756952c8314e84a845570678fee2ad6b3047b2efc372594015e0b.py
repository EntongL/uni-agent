import math

import torch
import triton
import triton.language as tl


PI: tl.constexpr = 2.0 * math.acos(0.0)


@triton.jit
def _acos_bisect(x, iters):
    # acos(x) in [0, pi]; cos strictly decreasing on [0, pi].
    # runtime-counted loop -> compiled once, not unrolled.
    # lo/hi are block-shaped (same layout as x) for consistent loop-carried type.
    lo = 0.0 * tl.abs(x)
    hi = PI + 0.0 * tl.abs(x)
    for _ in range(iters):
        mid = (lo + hi) * 0.5
        c = tl.cos(mid)
        lo = tl.where(c > x, mid, lo)
        hi = tl.where(c > x, hi, mid)
    return (lo + hi) * 0.5


@triton.jit
def _acos_clamp_min_kernel(x_ptr, out_ptr, min_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    a = _acos_bisect(xc, 40)
    s = tl.sin(a)
    s = tl.where(tl.abs(s) < 1e-6, 1e-6, s)
    a = a + (tl.cos(a) - xc) / s
    a = tl.where(xc <= -1.0, PI, a)
    a = tl.where(xc >= 1.0, 0.0, a)
    r = tl.maximum(a, min_value)
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, self.min_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
