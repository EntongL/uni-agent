import torch
import torch.nn as nn
import triton
import triton.language as tl


# GELU (exact): 0.5 * v * (1 + erf(v / sqrt(2)))  with v = x^2.
# erf via Abramowitz & Stegun 7.1.28 (rational, max err < 1e-7), which agrees
# with torch's erf to well within float32 rtol. Only tl.exp is used.

@triton.jit
def _pow_gelu_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    v = x * x

    y = v * 0.70710678118654752440
    ay = tl.abs(y)
    t = 1.0 / (1.0 + 0.3275911 * ay)
    p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
          - 0.284496337) * t + 0.254829592) * t
    r = 1.0 - p * tl.exp(-(y * y))
    r = tl.where(ay > 6.0, 1.0, r)  # asymptotic tail: erf -> +-1
    erf = tl.where(y >= 0.0, r, -r)
    out = 0.5 * v * (1.0 + erf)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
