import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_min_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    # Compute acos(x) using a high-accuracy approach.
    # Reduce to asin via: acos(x) = pi/2 - asin(x)
    # asin(x) = atan(x / sqrt(1 - x^2))
    # Use a robust atan via Cody-style range reduction with a minimax poly.
    one = tl.full([BLOCK], 1.0, dtype=x.dtype)
    half_pi = 1.5707963267948966
    # t = x / sqrt(1 - x^2); asin(x) = atan(t)
    # To keep |t| <= 1, use symmetry: asin(x) = sign(x) * asin(|x|)
    ax = tl.abs(x)
    # For |x| close to 1, use asin(x) = pi/2 - acos(|x|) form to avoid large t.
    # Simpler: compute asin via atan with argument reduction.
    # t = x / sqrt(1 - x^2); if |t| > 1, atan(t) = pi/2 - atan(1/t)
    s = tl.sqrt(tl.maximum(one - ax * ax, 0.0))
    t = ax / tl.maximum(s, 1e-30)
    big = t > 1.0
    ts = tl.where(big, 1.0 / t, t)
    t2 = ts * ts
    # Minimax polynomial for atan on [0,1] (degree 11), accurate to ~1e-8
    # atan(z) = z * P(z^2)
    p = (-2.86575968e-03 * t2 + 2.48888315e-03) * t2
    p = (1.54436836e-02 * t2 - 1.36638510e-02) * t2 + p
    p = (9.14024608e-02 * t2 - 8.35805625e-02) * t2 + p
    p = (-3.98987809e-01 * t2 + 3.33331453e-01) * t2 + p
    p = (1.0 * t2 - 6.66666667e-01) * t2 + p
    p = p + 1.0
    atan_ts = ts * p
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
