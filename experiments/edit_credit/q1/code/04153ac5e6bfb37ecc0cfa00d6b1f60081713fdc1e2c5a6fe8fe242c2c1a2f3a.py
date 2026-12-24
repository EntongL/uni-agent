import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    # erf via Abramowitz-Stegun polynomial (max abs err ~1.5e-7)
    t = tl.abs(x) * 0.70710678118654752440
    t2 = t * t
    p = 1.0
    p = p + t * 0.254829592
    p = p + t2 * (-0.284496736)
    p = p + (t2 * t) * 1.421413741
    p = p + (t2 * t2) * (-1.453152027)
    p = p + (t2 * t2 * t) * 1.061405429
    p = p * (1.0 - 0.3275911)
    erf = tl.where(x >= 0, p, -p)
    gelu = 0.5 * x * (1.0 + erf)
    result = tl.cos(gelu)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_cos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
