import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def gelu_fmod_v4(x_ptr, out_ptr, n_elements, mod, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask)
    # GELU using erf: 0.5 * x * (1 + erf(x / sqrt(2)))
    # Use a high-accuracy erf approximation (Winitzki / A&S style)
    # For better precision, compute in a way that minimizes float32 error
    # erf(x) ≈ 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x*x)
    # where t = 1/(1 + p*x), p=0.3275911
    # This is the Abramowitz & Stegun formula 7.1.26 with max error < 1.5e-7
    x_abs = tl.abs(xv)
    t = 1.0 / (1.0 + 0.3275911 * x_abs)
    t2 = t * t
    # polynomial: 1 - (((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t)
    poly = 0.254829592 * t
    poly = poly * t - 0.284496736
    poly = poly * t + 1.421413741
    poly = poly * t - 1.453152027
    poly = poly * t + 1.061405429
    poly = poly * t
    # exp(-x^2)
    expt = tl.exp(-x_abs * x_abs)
    erf_val = 1.0 - poly * expt
    # restore sign
    erf_xv = tl.where(xv >= 0, erf_val, -erf_val)
    y = 0.5 * xv * (1.0 + erf_xv)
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
        gelu_fmod_v4[grid](x, out, n_elements, self.mod, BLOCK=BLOCK)
        return out
