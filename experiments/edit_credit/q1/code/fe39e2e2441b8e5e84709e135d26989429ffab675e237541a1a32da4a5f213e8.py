import torch
import torch.nn as nn
import triton
import triton.language as tl


# asin Taylor coefficients a_n = (2n)! / (4^n (n!)^2 (2n+1)), exact fp64 values
_A0 = tl.constexpr(1.0)
_A1 = tl.constexpr(0.16666666666666666)
_A2 = tl.constexpr(0.075)
_A3 = tl.constexpr(0.044642857142857144)
_A4 = tl.constexpr(0.030381944444444444)
_A5 = tl.constexpr(0.022372159090909092)
_A6 = tl.constexpr(0.017352764423076924)
_A7 = tl.constexpr(0.01396484375)
_A8 = tl.constexpr(0.011551800896139705)

_HALF_PI = tl.constexpr(1.57079632679489661923)


@triton.jit
def _asin_unit(t):
    # Horner: t * (a0 + t2*(a1 + t2*(a2 + ... + t2*a8)))
    t2 = t * t
    p = _A8
    p = _A7 + t2 * p
    p = _A6 + t2 * p
    p = _A5 + t2 * p
    p = _A4 + t2 * p
    p = _A3 + t2 * p
    p = _A2 + t2 * p
    p = _A1 + t2 * p
    p = _A0 + t2 * p
    return t * p


@triton.jit
def _asin_rr(x):
    # asin(x) for x in [-1, 1] via range reduction so the poly sees |.|<=0.5
    ax = tl.abs(x)
    small = ax <= 0.5
    r = tl.sqrt(tl.maximum((1.0 - ax) * 0.5, 0.0))
    direct = _asin_unit(ax)
    red = _asin_unit(r)
    large = _HALF_PI - 2.0 * red
    apos = tl.where(small, direct, large)
    return tl.where(x >= 0.0, apos, -apos)


@triton.jit
def _sub_clamp_acos_kernel(X, SV, Out,
                           B, C, W, HW,
                           amin, amax,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    total = B * C * HW

    mask = offs < total

    # decompose flat (B, C, H, W) contiguous index -> channel c
    chw = offs // HW
    c = chw % C

    x = tl.load(X + offs, mask=mask, other=0.0)
    sv = tl.load(SV + c, mask=mask, other=0.0)

    y = x - sv
    y = tl.maximum(y, amin)
    y = tl.minimum(y, amax)
    y = _HALF_PI - _asin_rr(y)

    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, sub_value_shape, acos_min, acos_max):
        super().__init__()
        self.sub_value = nn.Parameter(torch.randn(sub_value_shape))
        self.acos_min = acos_min
        self.acos_max = acos_max

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        total = B * C * HW
        out = torch.empty_like(x)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _sub_clamp_acos_kernel[grid](
            x, self.sub_value, out,
            B, C, W, HW,
            self.acos_min, self.acos_max,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
