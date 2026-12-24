import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_f32(x):
    """
    High-precision erf approximation in float32.
    Uses the algorithm from Numerical Recipes / Chebyshev approximation.
    For |x| < 0.5: use Taylor series
    For |x| >= 0.5: use erfc approximation and erf = 1 - erfc
    """
    # We'll use a rational approximation that achieves ~1e-7 accuracy
    # Based on the approximation from Hart, Watson, and Waite (1968)
    # Simplified for float32

    ax = tl.abs(x)
    # Sign will be applied at the end

    # Use the Winitzki-like rational approximation for erfc(x) for x >= 0
    # erfc(x) ~= exp(-x^2 - 1.26551223 + 1.00002368*x + 0.37409196*x^2) / (1 + 0.14753031*x + 0.14993608*x^2 + 0.38144079*x^3)
    # This has max relative error ~1e-5 which might not be enough.

    # Better: Use the standard Chebyshev approximation for erf
    # For x in [0, 2.2], use polynomial in x^2
    # erf(x) = x * P(x^2) / Q(x^2)  ... this gets complex

    # Let me use a different strategy: the taylor series for small x,
    # and asymptotic for large x, with a rational fit in between.

    # Actually, the simplest high-accuracy approach for float32:
    # Use the fact that erf(x) = 2/sqrt(pi) * integral_0^x exp(-t^2) dt
    # And use a minimax polynomial approximation.

    # Coefficients for erf(x) approximation on [0, inf) using erfc for large x
    # Let's use the approach: for |x| <= 26/17 (~1.53):
    #   t = 1/(1 + 0.3275911*x)  [for x >= 0]
    #   erf(x) = 1 - (((((t*1.061405429 - t*1.453152027) + t*1.421413741) - t*0.284496336) + t*0.254829592) * t) * exp(-x*x)
    # This is the A&S 7.1.26 approximation with max error 1.5e-7

    x_pos = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x_pos)
    # Polynomial: 1 - ((((a1*t + a2)*t + a3)*t + a4)*t + a5)*t * exp(-x^2)
    # where the inner poly is: t*(a1 + t*(a2 + t*(a3 + t*(a4 + t*a5))))
    # A&S 7.1.26:
    # p1 = 0.254829592
    # p2 = -0.284496336
    # p3 = 1.421413741
    # p4 = -1.453152027
    # p5 = 1.061405429
    # erf(x) ~= 1 - (((((p5*t + p4)*t + p3)*t + p2)*t + p1)*t) * exp(-x*x)

    poly = ((((1.061405429 * t + (-1.453152027)) * t + 1.421413741) * t + (-0.284496336)) * t + 0.254829592) * t
    erfc_approx = poly * tl.math.exp(-x_pos * x_pos)
    erf_approx = 1.0 - erfc_approx

    # Apply sign
    erf_out = tl.where(x >= 0, erf_approx, -erf_approx)
    return erf_out


@triton.jit
def _gelu_hardswish_kernel(X_ptr, OUT_ptr, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # GELU exact: x * 0.5 * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.7071067811865476
    erf_val = _erf_f32(x * inv_sqrt2)
    gelu_x = x * 0.5 * (1.0 + erf_val)

    # Hardswish: x * relu6(x + 3) / 6
    gs_plus_3 = gelu_x + 3.0
    relu6_val = tl.minimum(tl.maximum(gs_plus_3, 0.0), 6.0)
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
