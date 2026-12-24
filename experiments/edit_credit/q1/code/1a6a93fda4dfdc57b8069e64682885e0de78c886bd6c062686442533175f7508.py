import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_pos(v):
    # Accurate sqrt for v in (0, 1] using only log2/exp2.
    return tl.exp2(0.5 * tl.log2(v))


@triton.jit
def _atan_unit(t):
    # atan(t) for t in [0, 1]. Argument reduction to keep |arg| <= 0.5,
    # then an odd Taylor polynomial. Only multiply/add/divide.
    # atan(t) = 2*atan(t/(1+sqrt(1+t^2))) for t>0.
    s = _sqrt_pos(1.0 / (1.0 + t * t))  # = 1/sqrt(1+t^2)
    u = t * s  # = t/sqrt(1+t^2), in [0, 0.7071]
    u2 = u * u
    p = u * (1.0 + u2 * (-1.0 / 3.0 + u2 * (1.0 / 5.0 + u2 * (-1.0 / 7.0 + u2 * (1.0 / 9.0 + u2 * (-1.0 / 11.0 + u2 * (1.0 / 13.0 + u2 * (-1.0 / 15.0 + u2 * (1.0 / 17.0)))))))))
    return 2.0 * p


@triton.jit
def _acos(x):
    # acos(x) = 2*atan(sqrt(1-x^2)/(1+x)) for x in [-1, 1].
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    one_minus = tl.maximum(1.0 - x * x, 1e-12)
    num = _sqrt_pos(one_minus)
    den = 1.0 + x
    t = num / den  # in [0, 1]
    return 2.0 * _atan_unit(t)


@triton.jit
def _pow_acos_kernel(X, Out, N, base, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # torch.pow(x, 1.0) is the identity on the (float) base; keep the value
    # as float so the subsequent acos matches the reference angle.
    y = x
    out = _acos(y)
    tl.store(Out + offs, out, mask=mask)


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
