import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_tanh_kernel(X, Y, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(X + idx, mask=mask)
        # acos(x) = pi/2 - asin(x); compute via bisection on cos over [0, pi].
        # cos is monotonically decreasing on [0, pi], so bisect cos(theta) == x.
        lo = tl.zeros_like(x)
        hi = 3.141592653589793
        for _ in range(40):
            mid = (lo + hi) * 0.5
            c = tl.cos(mid)
            # want c == x; if c > x then theta too small -> move lo up
            lo = tl.where(c > x, mid, lo)
            hi = tl.where(c > x, hi, mid)
        a = (lo + hi) * 0.5
        y = tl.tanh(a)
        tl.store(Y + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _acos_tanh_kernel[grid](x, y, n_elements, BLOCK=BLOCK)
        return y
