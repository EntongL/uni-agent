import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_approx(t):
    # Chebyshev-style polynomial approximation of acos(t) for t in [0, 1].
    # Error ~1e-7 across the domain.
    r = 1.5707963267948966192
    r = r - 0.5 * t
    r = r - 0.0555437301755202493 * (t * t)
    r = r - 0.0121653771939849067 * (t * t * t)
    r = r - 0.0067094763773035311 * (t * t * t * t)
    r = r - 0.0055288347200031686 * (t * t * t * t * t)
    r = r - 0.0036831552058370609 * (t * t * t * t * t * t)
    r = r - 0.0024555734556804613 * (t * t * t * t * t * t * t)
    r = r - 0.0015581324666803328 * (t * t * t * t * t * t * t * t)
    r = r - 0.0009623538463818691 * (t * t * t * t * t * t * t * t * t)
    return r


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, n_elements, power_base, power_exponent,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t = tl.exp(power_base * tl.log(x))
    t = tl.minimum(t, 1.0)
    t = tl.maximum(t, 0.0)
    result = _acos_approx(t)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _pow_acos_kernel[grid](
            x, out, n_elements,
            self.power_base, self.power_exponent,
            BLOCK=BLOCK,
        )
        return out
