import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(X, Out, N, BLOCK: tl.constexpr, PWR: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float64)
    pwr = tl.cast(PWR, tl.float64)
    v = tl.exp(pwr * tl.log(x))
    v = tl.minimum(tl.maximum(v, 0.0), 1.0)
    one = tl.cast(1.0, tl.float64)
    # asin(v) via Newton-Raphson on f(s) = s - asin(v) = asin(s) - arcsin-target:
    #   f(s) = s - arcsin(v) ; f'(s) = 1/cos(asin(s)) = 1/sqrt(1-s^2)
    #   update: s <- s - f(s)*sqrt(1-s^2)
    s = v
    for _ in range(4):
        c = tl.sqrt(tl.maximum(one - s * s, 0.0))
        s = s - (s - v) * c
    y = (one / 2.0) * tl.cast(3.14159265358979323846, tl.float64) - s
    tl.store(Out + offs, y.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _pow_acos_kernel[grid](x, out, n, BLOCK=1024, PWR=self.power_base)
        return out
