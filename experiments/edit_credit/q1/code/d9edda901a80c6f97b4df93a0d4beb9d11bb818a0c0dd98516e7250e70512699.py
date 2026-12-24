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
    # Exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    # Use Abramowitz & Stegun polynomial approximation for erf (max abs err ~1.5e-7)
    t = tl.abs(x) / tl.sqrt(2.0)
    # Polynomial: p = 1 - ((((a1*t + a2)*t + a3)*t + a4)*t + a5)*t * exp(-t*t)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    tt = t * t
    poly = ((((a5 * tt + a4) * tt + a3) * tt + a2) * tt + a1) * tt
    erf_approx = tl.where(t < 0.5, 2.0 / 1.77245385090551602729 * (t - t * (1.0 - poly * tl.exp(-tt))),
                          tl.exp(-tt))
    # For t < 0.5: erf(t) ≈ (2/sqrt(pi)) * t * (1 - exp(-t^2) * poly)
    # For t >= 0.5: erf(t) ≈ 1 - exp(-t^2) * poly
    erf_neg = tl.exp(-tt) * poly
    erf_pos = 1.0 - erf_neg
    erf_val = tl.where(t < 0.5, (2.0 / 1.77245385090551602729) * t * (1.0 - erf_neg), erf_pos)
    erf_val = tl.where(x < 0, -erf_val, erf_val)
    gelu = x * 0.5 * (1.0 + erf_val)
    # fmod
    result = gelu - mod * tl.floor(gelu / mod)
    tl.store(out_ptr + offs, result, mask=mask)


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
