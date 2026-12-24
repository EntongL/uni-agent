import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel(x_ptr, out_ptr, n_elements, mod, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # GELU exact: 0.5 * x * (1 + erf(x / sqrt(2)))
    # Compute erf using Numerical Recipes 7.1.26 rational approximation
    # Accurate to ~1.5e-7 for all x
    sqrt_two = 1.4142135623730951
    ax = tl.abs(x) / sqrt_two  # |x| / sqrt(2), the argument to erf
    # For the erf approximation, we need erf(ax) then apply sign
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    t = 1.0 / (1.0 + p * ax)
    # polynomial: a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
    poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
    erf_val = 1.0 - poly * tl.exp(-ax * ax)
    # Apply sign: erf(x/sqrt(2)) = sign(x) * erf(|x|/sqrt(2))
    erf_signed = tl.where(x >= 0, erf_val, -erf_val)
    y = 0.5 * x * (1.0 + erf_signed)
    # fmod: y - mod * trunc(y/mod)
    ym = y / mod
    trunc_ym = tl.where(ym >= 0, tl.math.floor(ym), tl.math.ceil(ym))
    res = y - trunc_ym * mod
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_fmod_kernel[grid](x, out, n_elements, self.mod, BLOCK=BLOCK)
        return out
