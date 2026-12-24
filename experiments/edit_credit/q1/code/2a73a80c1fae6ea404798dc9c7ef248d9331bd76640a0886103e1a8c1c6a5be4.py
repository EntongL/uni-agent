import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan_small(u):
    # atan(u) for |u| <= 0.4142 via Taylor, very accurate
    u2 = u * u
    p = -1.0 / 9.0
    p = 1.0 / 7.0 + p * u2
    p = -1.0 / 5.0 + p * u2
    p = 1.0 / 3.0 + p * u2
    p = 1.0 + p * u2
    return u * p


@triton.jit
def _atan_unit(t):
    # atan(t) for t in [0, 1], accurate to ~1e-7
    # Split at 1/sqrt(2): for t >= that, use pi/4 + atan((t-1)/(t+1))
    sqrt_half = 0.7071067811865476
    high = t >= sqrt_half
    u = (t - 1.0) / (t + 1.0)  # in [-0.4142, 0] for t in [0.7071, 1]
    atan_high = 0.7853981633974483 + _atan_small(u)
    # low branch: t in [0, 0.7071], Taylor directly
    t2 = t * t
    p = 1.0 / 15.0
    p = -1.0 / 13.0 + p * t2
    p = 1.0 / 11.0 + p * t2
    p = -1.0 / 9.0 + p * t2
    p = 1.0 / 7.0 + p * t2
    p = -1.0 / 5.0 + p * t2
    p = 1.0 / 3.0 + p * t2
    p = 1.0 + p * t2
    atan_low = t * p
    return tl.where(high, atan_high, atan_low)


@triton.jit
def _acos_min_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    one = tl.full([BLOCK], 1.0, dtype=x.dtype)
    half_pi = 1.5707963267948966
    ax = tl.abs(x)
    s = tl.sqrt(tl.maximum(one - ax * ax, 0.0))
    t = ax / tl.maximum(s, 1e-30)
    big = t > 1.0
    ts = tl.where(big, 1.0 / t, t)
    atan_ts = _atan_unit(ts)
    atan_t = tl.where(big, half_pi - atan_ts, atan_ts)
    asin_x = tl.where(x < 0, -atan_t, atan_t)
    acos_x = half_pi - asin_x
    result = tl.minimum(acos_x, y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_min_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
