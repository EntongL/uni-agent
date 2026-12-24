import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma via Lanczos approximation (g=7, standard coefficients)
    # valid for x > 0
    g = 7
    # p coefficients
    p0 = 0.99999999999980993
    p1 = 676.5203681218851
    p2 = -1259.1392167224028
    p3 = 771.32342877765313
    p4 = -176.61502916214059
    p5 = 12.507343278686905
    p6 = -0.13857109526572012
    p7 = 9.9843695780195716e-6
    p8 = 1.5056327351493116e-7
    # reflection / argument reduction
    # shift x down until in [0.5, 1.5)
    z = x
    result = tl.zeros_like(x)
    # iterate: digamma(z) = digamma(z+1) - 1/z
    # bring z up to >= 10 for Lanczos stability
    for _ in range(0, 10):
        cond = z < 10.0
        z = tl.where(cond, z + 1.0, z)
        result = tl.where(cond, result - 1.0 / (x), result)
    # Lanczos: digamma(z) = log(z) - 0.5/z - sum... use series
    # Use: digamma(z) = log(z) - 1/(2z) - sum_{k=1}^{inf} B_{2k}/(2k z^{2k})
    # Simpler: use the standard reflection via log series
    # digamma(z) = ln(z) - 1/(2z) - sum_{k=1}^{4} B_{2k}/(2k * z^{2k})
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    # Bernoulli numbers: B2=1/6, B4=-1/30, B6=1/42, B8=-1/30
    series = (inv_z2 * (1.0 / 6.0)
              + inv_z2 * inv_z2 * (-1.0 / 30.0)
              + inv_z2 * inv_z2 * inv_z2 * (1.0 / 42.0)
              + inv_z2 * inv_z2 * inv_z2 * inv_z2 * (-1.0 / 30.0))
    dig = tl.log(z) - 0.5 * inv_z - series
    dig = dig + result
    out = tl.cumsum(dig, axis=0)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK = max(16, triton.next_power_of_2(n))
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
