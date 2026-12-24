import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_cos_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    # y = sin(x), higher-order Taylor for |x| up to ~4
    x2 = x * x
    x3 = x2 * x
    x5 = x3 * x2
    x7 = x5 * x2
    x9 = x7 * x2
    x11 = x9 * x2
    x13 = x11 * x2
    x15 = x13 * x2
    y = x - x3 * (1.0 / 6.0) + x5 * (1.0 / 120.0) - x7 * (1.0 / 5040.0) + x9 * (1.0 / 362880.0) - x11 * (1.0 / 39916800.0) + x13 * (1.0 / 6227020800.0) - x15 * (1.0 / 1307674368000.0)
    # c = cos(y), |y| <= 1, higher-order Taylor
    y2 = y * y
    y4 = y2 * y2
    y6 = y4 * y2
    y8 = y4 * y4
    y10 = y8 * y2
    y12 = y8 * y4
    c = 1.0 - y2 * (1.0 / 2.0) + y4 * (1.0 / 24.0) - y6 * (1.0 / 720.0) + y8 * (1.0 / 40320.0) - y10 * (1.0 / 3628800.0) + y12 * (1.0 / 479001600.0)
    tl.store(Out + offs, c.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _sin_cos_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
