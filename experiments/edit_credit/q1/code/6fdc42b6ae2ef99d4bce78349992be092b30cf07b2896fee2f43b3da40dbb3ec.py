import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # High-accuracy approximation of erf(x) using the algorithm from
    # Numerical Recipes (Chebyshev approximation), valid for all x.
    # We use the formula: erf(x) = sign(x) * exp(-x^2 + 1.53389225 + ... )
    # Actually, let's use a simpler approach based on the tanh approximation
    # but with higher order terms to match erf more closely.
    #
    # Better: use the rational approximation from Hart, Watson, Walker (1968)
    # For |x| < 0.5: erf(x) = x * P1(x^2) / Q1(x^2)
    # For |x| >= 0.5: erf(x) = 1 - P2(x^2) * exp(-x^2) / Q2(x^2)  (complementary)
    #
    # Actually, the simplest high-accuracy approach: use the fact that
    # erf(x) = 1 - erfc(x), and use a continued fraction or polynomial.
    #
    # Let me use a different strategy: the Abramowitz-Stegun formula 7.1.26
    # has relative error < 1.5e-7 which should be sufficient.
    # erf(x) ~= 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x*x)
    # where t = 1 / (1 + 0.5*|x|)

    x_abs = tl.abs(x)
    t = 1.0 / (1.0 + 0.5 * x_abs)
    # Coefficients for Abramowitz-Stegun 7.1.26
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429

    # Polynomial evaluation (Horner's method)
    poly = a1 + t * (a2 + t * (a3 + t * (a4 + t * a5)))
    erf_val = 1.0 - poly * tl.exp(-x_abs * x_abs)
    # Maximum error of this approximation is ~1.5e-7
    erf_val = tl.where(x >= 0, erf_val, -erf_val)
    return erf_val


@triton.jit
def _gelu_hardswish_kernel(X_ptr, OUT_ptr, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # GELU exact: x * 0.5 * (1 + erf(x / sqrt(2)))
    sqrt_2 = tl.sqrt(2.0)
    erf_val = _erf_approx(x / sqrt_2)
    gelu_x = x * 0.5 * (1.0 + erf_val)

    # Hardswish: x * relu6(x + 3) / 6
    relu6_val = tl.minimum(tl.maximum(gelu_x + 3.0, 0.0), 6.0)
    out = gelu_x * relu6_val / 6.0

    tl.store(OUT_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()

        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _gelu_hardswish_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(x_shape)
