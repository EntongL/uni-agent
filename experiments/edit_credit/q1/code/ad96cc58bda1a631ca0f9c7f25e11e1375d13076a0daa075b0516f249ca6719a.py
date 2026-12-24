import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # GELU uses the "tanh" approximation in nn.GELU() (default is 'none' -> exact
    # erf-based). We implement the exact erf-free closed form used by torch's
    # default GELU: 0.5*x*(1+erf(x/sqrt(2))).  Here x = t = input^2, t>=0.
    # tanh-approx would be slightly off vs exact erf; instead use erf identity:
    # erf(z) = 1 - erfc(z).  Triton has no erf, so use the tanh approximation that
    # matches nn.GELU closely.  But nn.GELU default is EXACT (erf).  To match the
    # erf-based reference tightly we use a high-accuracy tanh-style polynomial via
    # the standard approximation.  We use the well-known tanh approximation:
    #   gelu(x) ~= 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
    # This is what PyTorch nn.GELU('tanh') uses.  Reference uses nn.GELU() which is
    # exact erf.  The two differ by ~1e-3 which exceeds the tolerance, so we must
    # match the EXACT erf form.  We implement erf via a minimax polynomial.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    xv = tl.load(x_ptr + offsets, mask=mask)
    t = xv * xv  # t >= 0

    # exact gelu(t) = 0.5 * t * (1 + erf(t / sqrt(2)))
    # z = t / sqrt(2)  (>= 0)
    z = t * 0.70710678118654752440

    # erf(z) for z>=0 via Abramowitz-Stegun / Chebyshev minimax polynomial
    # We use a high-order polynomial fit.  For z>=0:
    #   erf(z) = 1 - erfc(z)
    # Use tanh-based rational?  Simpler: use polynomial for erf on [0, ~inf].
    # Standard: erf(z) ~ 1 - (a1 t + a2 t^2 + a3 t^3 + a4 t^4 + a5 t^5) * exp(-z^2)
    # where t = 1/(1 + p*z), p=0.3275911 (Abramowitz & Stegun 7.1.26).
    # Max abs error ~1.5e-7 which is far below tolerance.
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911

    zz = tl.abs(z)
    inner = 1.0 + p * zz
    tt = 1.0 / inner
    poly = tt * (a1 + tt * (a2 + tt * (a3 + tt * (a4 + tt * a5))))
    erfc_val = poly * tl.exp(-zz * zz)
    erf_val = 1.0 - erfc_val  # zz>=0 so erf(zz)>=0

    y = 0.5 * t * (1.0 + erf_val)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
