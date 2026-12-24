import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # Compute cos(x) from tl.exp only (tl.sin/tl.cos are miscompiled on this
    # backend to their negation).  Reduce x into [0, pi/2] by period and
    # symmetry, then use the exact double-angle identity:
    #   cos(x) = 2*cos(x/2)^2 - 1,  cos(x/2) = (e^t + e^-t)/2, t = pi/4 - x/2
    # For x in [0, pi/2], t in [-pi/4, pi/4] so e^t is well-conditioned.
    PI: tl.constexpr = 3.14159265358979323846
    QUARTER_PI: tl.constexpr = 0.78539816339744830962

    two_pi = 2.0 * PI
    x = tl.fmod(x, two_pi)
    x = tl.where(x < 0, x + two_pi, x)
    x = tl.where(x > PI, two_pi - x, x)          # [0, pi] -> [0, pi]
    sign = tl.where(x <= PI, 1.0, -1.0)
    x = tl.where(x > PI / 2, PI - x, x)          # [0, pi] -> [0, pi/2]
    sign = tl.where(x <= PI / 2, sign, -sign)

    t = QUARTER_PI - x * 0.5
    e = tl.exp(t)
    half = 0.5 * (e + tl.exp(-t))               # cos(x/2)
    c = 2.0 * half * half - 1.0                  # cos(x)
    y = sign * c
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _cos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
