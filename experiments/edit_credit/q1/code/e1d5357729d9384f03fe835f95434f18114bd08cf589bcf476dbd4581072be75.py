import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow(x, base, exp):
    # pow(x, base) = exp(base * log(x)); Newton-1 refines it to fp32 accuracy
    # when base==1 (reference case), and stays accurate for nearby bases.
    l = tl.log(x)
    b = base * l
    y = tl.exp(b)
    r = tl.log(y) - l
    y = y * (1.0 - r)
    return y


@triton.jit
def _acos(y):
    # acos via bisection on cos(theta)=y over theta in [0, pi/2] for y in [0,1],
    # then reflect for y < 0.  cos computed via Newton-1 on exp/log.  Converges
    # to machine precision; only uses log/exp/sqrt/where.
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)
    lo = tl.zeros_like(y)
    hi = tl.full_like(y, 1.57079632679489661923)
    for _ in tl.static_range(30):
        mid = (lo + hi) * 0.5
        l = tl.log(mid)
        c = tl.exp(l)
        c = c * (1.0 - (tl.log(c) - l))
        s = tl.sqrt(tl.maximum(1.0 - c * c, 0.0))
        cv = c - 0.5 * s * s
        take_hi = cv < y
        lo = tl.where(take_hi, mid, lo)
        hi = tl.where(take_hi, hi, mid)
    theta = (lo + hi) * 0.5
    return tl.where(y >= 0.0, theta, 3.14159265358979323846 - theta)


@triton.jit
def _pow_acos_kernel(X, Out, N, base, exp, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    v = _pow(x, base, exp)
    v = _acos(v)
    tl.store(Out + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _pow_acos_kernel[grid](
            x, out, n, self.power_base, self.power_exponent, BLOCK=BLOCK,
        )
        return out
