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
    # acos(x) = 2 * atan2(sqrt(1 - x^2), 1 + x)
    # Use atan2 via arctan identity: atan2(a, b) = 2*atan(a/(b+sqrt(a^2+b^2)))
    one = tl.full([BLOCK], 1.0, dtype=x.dtype)
    s = tl.sqrt(tl.maximum(one - x * x, 0.0))
    denom = one + x
    # atan2(s, denom): handle via atan of ratio with quadrant fix
    # Since x in [-1,1], denom = 1+x in [0,2], s >= 0, angle in [0, pi]
    # atan2(s, denom) = atan(s/denom) when denom>0; = pi/2 when denom==0
    ratio = s / tl.maximum(denom, 1e-30)
    # atan via polynomial (minimax) on [0, inf]; use identity atan(t) = pi/2 - atan(1/t) for t>1
    t = ratio
    big = t > 1.0
    t_small = tl.where(big, 1.0 / t, t)
    t2 = t_small * t_small
    # atan(t) ~ t - t^3/3 + t^5/5 - t^7/7 + t^9/9 - t^11/11 (converges for |t|<=1)
    atan_t = t_small * (1.0 + t2 * (-1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (-1.0 / 7.0 + t2 * (1.0 / 9.0 - t2 / 11.0)))))
    atan_val = tl.where(big, 1.5707963267948966 - atan_t, atan_t)
    acos_x = 2.0 * atan_val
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
