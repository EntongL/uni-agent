import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    # Use the standard Abramowitz-Stegun erf approximation:
    #   erf(z) ~= sign(z) * (1 - (((((a5*t+a4)*t+a3)*t+a2)*t+a1)*t) * exp(-z*z))
    #   t = 1 / (1 + p*z),  p = 0.3275911, z = |x|
    # Coefficients for the polynomial in t (for exp(-z^2) form):
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911
    z = tl.abs(x)
    t = 1.0 / (1.0 + p * z)
    poly = a1 + t * (a2 + t * (a3 + t * (a4 + t * a5)))
    erf = 1.0 - poly * tl.exp(-z * z)
    erf = tl.where(x >= 0, erf, -erf)
    gelu = 0.5 * x * (1.0 + erf)
    result = tl.cos(gelu)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_cos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
