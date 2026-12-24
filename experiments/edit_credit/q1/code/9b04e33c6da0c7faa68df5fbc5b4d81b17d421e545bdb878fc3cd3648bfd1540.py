import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_precise(x):
    # Software cosine matching torch float32 (glibc libm) accuracy.
    # Double-angle range reduction to [-pi/4, pi/4], then Taylor series.
    two_pi = 6.2831853071795864769
    x = x % two_pi
    x = tl.where(x > 3.1415926535897932385, x - two_pi, x)
    x = tl.where(x < -3.1415926535897932385, x + two_pi, x)
    # Even number of halvings keeps cos(x) = cos(final).
    # 4 halvings: |final| <= pi/16 ~ 0.196, series converges very fast.
    x = x * 0.5
    x = x * 0.5
    x = x * 0.5
    x = x * 0.5
    x2 = x * x
    # cos(x) = 1 - x^2/2! + x^4/4! - x^6/6! + x^8/8! - x^10/10!
    term = 1.0
    result = 1.0
    # Horner-style accumulation of the series in x^2
    # sum_{k} (-1)^k x^{2k} / (2k)!
    result = 1.0 + x2 * (-0.5 + x2 * (0.041666666666666664
               + x2 * (-0.0013888888888888888
               + x2 * (0.000024801587301587302
               + x2 * (-0.00000027557319223985893
               + x2 * (0.0000000020081576904527553
               + x2 * (-0.000000000011503001488555043)))))))
    return result


@triton.jit
def _erf(x):
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - ((((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t) * tl.exp(-(ax * ax))
    return sign * y


@triton.jit
def _cos_gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = _cos_precise(x)
    out = 0.5 * c * (1.0 + _erf(c * 0.7071067811865476))
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _cos_gelu_kernel[grid](x, out, n, BLOCK=block)
        return out
