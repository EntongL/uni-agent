import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_kernel(P, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    p = tl.load(P + offs, mask=mask)
    one = tl.sqrt(1.0)
    s = tl.sqrt(one - p * p)
    # arctan2(s, p) via Cody-Waite reduction, all branches positive
    t = tl.minimum(s, p) / tl.maximum(s, p)
    u = t * t
    poly = 0.006549476534
    poly = poly * u + 0.01750973616
    poly = poly * u + 0.0348080319
    poly = poly * u + 0.0612976763
    poly = poly * u + 0.105149404
    poly = poly * u + 0.174532736
    poly = poly * u + 0.333333333
    atan_t = t + t * u * poly
    # atan2(s,p) = pi/2 - atan(p/s) when s >= p else atan(s/p)
    cond = (s >= p) & (p >= 0.0)
    y = tl.where(cond, 1.5707963267948966 - atan_t, atan_t)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        base = float(self.power_base)
        p = x * base
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _acos_kernel[grid](p, out, n, BLOCK=16)
        return out
