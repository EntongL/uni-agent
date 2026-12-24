import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # Piecewise initial guess for acos(x) on [0,1]
    # near x=1: acos ~ sqrt(2*(1-x)); near x=0: acos ~ pi/2 - sqrt(2*x)
    hi = tl.sqrt(tl.maximum(2.0 * (1.0 - x), 0.0))
    lo = 1.5707963267948966 - tl.sqrt(tl.maximum(2.0 * x, 0.0))
    y = tl.where(x > 0.5, hi, lo)
    # Newton-Raphson: solve cos(y) = x, y += (cos(y)-x)/sin(y)
    for _ in range(4):
        s = tl.sin(y)
        c = tl.cos(y)
        y = y + (c - x) / s
    y = tl.maximum(y, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _acos_clamp_kernel[grid](x, out, n, BLOCK=block)
        return out
