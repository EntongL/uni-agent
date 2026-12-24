import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan_approx(z):
    # atan(z) for z in [0, 1] via minimax-style polynomial in z^2
    z2 = z * z
    # coefficients for atan(z) ~ z * P(z^2)
    p = 0.0000000000
    p = p + 0.0000000000
    # Use a degree-7 polynomial in z^2 fitted to atan(z)/z on [0,1]
    c0 = 1.0
    c1 = -0.3333333333333333
    c2 = 0.2000000000000000
    c3 = -0.14285714285714285
    c4 = 0.11428571428571428
    c5 = -0.09523809523809523
    c6 = 0.08333333333333333
    c7 = -0.07407407407407407
    r = c7
    r = r * z2 + c6
    r = r * z2 + c5
    r = r * z2 + c4
    r = r * z2 + c3
    r = r * z2 + c2
    r = r * z2 + c1
    r = r * z2 + c0
    return z * r


@triton.jit
def _acos_floor_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # clamp to valid acos domain
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    one = tl.full([BLOCK], 1.0, dtype=x.dtype)
    # acos(x) = 2 * atan(sqrt((1-x)/(1+x)))
    num = one - x
    den = one + x
    # handle x == -1 -> den == 0 -> acos = pi
    ratio = tl.where(den > 0, num / den, 0.0)
    z = tl.sqrt(tl.maximum(ratio, 0.0))
    a = 2.0 * _atan_approx(z)
    a = tl.where(den <= 0, 3.141592653589793, a)
    y = tl.floor(a)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_floor_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
