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
    # Abramowitz & Stegun polynomial approximation for erf
    t = tl.abs(x) * 0.70710678118654752440  # x / sqrt(2)
    tt = t * t
    poly = ((((1.061405429 * tt - 1.453152027) * tt + 1.421413741) * tt
             - 0.284496736) * tt + 0.254829592) * tt
    e = tl.exp(-tt)
    erf_pos = tl.where(t < 0.5,
                       1.12837916709551257390 * t * (1.0 - e * poly),
                       1.0 - e * poly)
    erf_val = tl.where(x < 0, -erf_pos, erf_pos)
    gelu = x * 0.5 * (1.0 + erf_val)
    # fmod via robust floor: floor(z) = z - (z % 1), with non-negative remainder
    z = gelu / mod
    r = z - (z % 1)
    fl = z - r
    result = gelu - fl * mod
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
