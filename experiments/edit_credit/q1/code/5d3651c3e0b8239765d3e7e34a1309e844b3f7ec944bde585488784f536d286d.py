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
    t = tl.abs(x) * 0.70710678118654752440  # |x| / sqrt(2)
    small = t < 0.9
    # erf(t) = (2/sqrt(pi)) * t * (1 + q(t^2)), q = sum_{k>=1} (t^2)^k/(2k-1)!!
    # Horner evaluation of q as a polynomial in w = t^2 (all vector ops).
    w = t * t
    q = ((((w * 0.10734439457618338372 + 0.17175082696749833790) * w
          + 0.34350165393499667580) * w + 0.68700330786999335161) * w
        + 1.37400661573998670322) * w + 1.0
    erf_taylor = (2.0 / 1.77245385090551602729) * t * q
    # A&S complement for the tail: erf(t) = 1 - exp(-t^2) * poly
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    poly = ((((a5 * w + a4) * w + a3) * w + a2) * w + a1) * w
    erf_tail = 1.0 - tl.exp(-w) * poly
    erf_pos = tl.where(small, erf_taylor, erf_tail)
    erf_val = tl.where(x < 0, -erf_pos, erf_pos)
    gelu = x * 0.5 * (1.0 + erf_val)
    # fmod (sign of dividend, like torch.fmod)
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
