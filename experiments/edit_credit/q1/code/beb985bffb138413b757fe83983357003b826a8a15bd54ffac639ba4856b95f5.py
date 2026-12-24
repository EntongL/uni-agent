import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan(x):
    # atan(x) = 2 * atan(x / (1 + sqrt(1 + x*x))), argument |t| <= 0.7071
    a = tl.abs(x)
    t = a / (1.0 + tl.sqrt(1.0 + x * x))
    # Odd polynomial (odd powers only) for atan(t)
    p = t * (1.0 + t * t * (-1.0 / 3.0 + t * t * (1.0 / 5.0 + t * t * (-1.0 / 7.0 + t * t * (1.0 / 9.0 + t * t * (-1.0 / 11.0 + t * t * (1.0 / 13.0 + t * t * (-1.0 / 15.0 + t * t * (1.0 / 17.0)))))))))
    return tl.where(x >= 0, p, -p)


@triton.jit
def _acos(x):
    # acos(x) = atan2(1, x) = 2*atan(1/x) + sign(x)*pi/2
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    two = 2.0 * _atan(1.0 / x)
    return two + tl.where(x >= 0, 0.7853981633974483, -0.7853981633974483)


@triton.jit
def _pow_acos_kernel(X, Out, N, base, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = _acos(tl.exp2(tl.log2(x) * base))
    tl.store(Out + offs, y, mask=mask)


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
        _pow_acos_kernel[grid](x, out, n, self.power_base, BLOCK=BLOCK)
        return out
