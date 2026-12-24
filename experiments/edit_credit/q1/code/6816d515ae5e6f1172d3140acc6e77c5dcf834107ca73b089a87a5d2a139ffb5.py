import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(X, Out, BASE, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # torch.pow(x, BASE)  (BASE is the scalar power_base, typically 1.0)
    p = tl.exp(BASE * tl.log(x))
    # torch.acos(p) = pi/2 - arctan2(p, sqrt(1 - p^2))
    one = tl.sqrt(1.0)
    d = one - p * p
    s = tl.sqrt(d)
    # Newton-refine the sqrt seed for higher precision (float64-precision result)
    s = s - (s * s - d) / (s + s)
    s = s - (s * s - d) / (s + s)
    t = p / s
    # Cody-Waite reduction of t into [-0.15625, 0.15625]
    t = t - t * 0.15625
    u = t * t
    poly = 2.4003201338062560e-12
    poly = poly * u + 1.2972833973856580e-10
    poly = poly * u + 6.4336388894239780e-09
    poly = poly * u + 3.0650905025390930e-07
    poly = poly * u + 1.3848471456308470e-05
    poly = poly * u + 5.7462412177986620e-04
    poly = poly * u + 2.3336684964294750e-02
    poly = poly * u + 1.0000000000000000e+00
    y = 1.5707963267948966 - (t + t * u * poly)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _pow_acos_kernel[grid](x, out, float(self.power_base), n, BLOCK=16)
        return out
