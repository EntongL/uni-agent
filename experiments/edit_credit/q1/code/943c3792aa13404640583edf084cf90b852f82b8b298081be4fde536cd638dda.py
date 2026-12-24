import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via Lanczos approximation
    g = 7.0
    # coefficients for Lanczos approximation
    p0 = 0.99999999999980993
    p1 = 676.5203681218851
    p2 = -1259.1392167224028
    p3 = 771.32342877765313
    p4 = -176.61502916214059
    p5 = 12.507343278686905
    p6 = -0.13857109526572012
    p7 = 9.9843695780195716e-6
    p8 = 1.5056327351493116e-7

    z = x + g - 0.5
    result = p0
    result += p1 / (z + 1.0)
    result += p2 / (z + 2.0)
    result += p3 / (z + 3.0)
    result += p4 / (z + 4.0)
    result += p5 / (z + 5.0)
    result += p6 / (z + 6.0)
    result += p7 / (z + 7.0)
    result += p8 / (z + 8.0)

    t = z + g - 1.0
    log_val = tl.log(result / t)
    # log(z + g - 1) - log(t) + log(result)
    # Actually: log(Gamma(z+g)) approximation
    # digamma(z) = log(result) - log(t) - 1/(2*(z)) ... let me use the standard formula
    # Psi(z) = log(z + g - 0.5) - 1/(2*(z+g-0.5)) ... no
    # Standard: Psi(z) = log(A) - log(z + g - 0.5) where A = result/t...
    # Let me use: Psi(z) = log(result) - log(z + g - 0.5) - 1/(2*z)
    # Actually the correct Lanczos digamma:
    # Psi(z) = log(sum) - log(z + g - 0.5) - 1/(2*(z+g-0.5)) + ...
    # Simpler: use the series expansion for digamma
    # Psi(z) = log(z) - 1/(2*z) - 1/(12*z^2) + 1/(120*z^4) - ...
    # For the Lanczos approach:
    # Gamma(z) = result / (z + g - 1) * sqrt(2*pi)
    # log(Gamma(z)) = log(result) - log(z + g - 1) + log(sqrt(2*pi))
    # Psi(z) = d/dz log(Gamma(z))
    # Using the reflection and recurrence...
    # Let me just use the asymptotic series which works well for z > 0.5
    # For small z, use recurrence: Psi(z+1) = Psi(z) + 1/z
    # So Psi(z) = Psi(z+n) - sum(1/(z+k) for k=0..n-1)

    # Use asymptotic expansion for large argument
    # First, shift z up until z >= 8
    # Psi(z) = Psi(z + n) - sum_{k=0}^{n-1} 1/(z+k)
    # For z >= 8: Psi(z) ≈ log(z) - 1/(2z) - 1/(12z^2) + 1/(120z^4) - 1/(252z^6)

    # Shift
    n_shift = 8
    z_shifted = x + n_shift
    # subtract the recurrence terms
    corr = tl.zeros_like(x)
    for k in tl.range(0, n_shift):
        corr = corr + 1.0 / (x + k)

    # Asymptotic expansion at z_shifted
    inv_z = 1.0 / z_shifted
    inv_z2 = inv_z * inv_z
    psi_approx = tl.log(z_shifted) - 0.5 * inv_z - inv_z2 / 12.0 + inv_z2 * inv_z2 / 120.0

    result = psi_approx - corr
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
