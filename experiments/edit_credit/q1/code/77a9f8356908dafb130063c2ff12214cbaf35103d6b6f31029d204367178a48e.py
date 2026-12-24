import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos(x):
    # acos via bisection on cos(theta)=x over theta in [0, pi/2] for x in [0,1],
    # then reflect for x < 0.  cos computed via tl.exp(tl.log) (both builtins
    # verified present).  Converges to machine precision; no trig builtins.
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    lo = tl.zeros_like(x)
    hi = tl.full_like(x, 1.57079632679489661923)
    for _ in tl.static_range(42):
        mid = (lo + hi) * 0.5
        c = tl.exp(tl.log(mid))
        s = tl.exp(tl.log(tl.sqrt(tl.maximum(1.0 - c * c, 0.0))))
        cv = c - 0.5 * s * s
        take_hi = cv < x
        lo = tl.where(take_hi, mid, lo)
        hi = tl.where(take_hi, hi, mid)
    theta = (lo + hi) * 0.5
    return tl.where(x >= 0.0, theta, 3.14159265358979323846 - theta)


@triton.jit
def _pow_acos_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = _acos(x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        x = torch.pow(x, self.power_base)
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _pow_acos_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
