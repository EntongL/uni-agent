import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma via Lanczos approximation
    # psi(z) = log(z) - 1/(2z) - sum_{k=1}^{7} B_{2k}/(2k * (z+k)) ... use standard form
    # Use reflection/series: for z>0, psi(z) = ln(z) - 1/(2z) - sum_{k=1}^{inf} B_{2k}/(2k z^{2k})
    # Simpler: use the identity psi(z) = -gamma + sum_{k=0}^{inf} (1/(k+1) - 1/(k+z))
    # For numerical stability use: psi(z) = ln(z) - 1/(2z) - sum_{k=1}^{N} B_{2k}/(2k * z^{2k})
    # Bernoulli numbers B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66, B12=-691/2730
    z = x
    result = tl.log(z) - 1.0 / (2.0 * z)
    z2 = z * z
    inv = 1.0 / z2
    # B2/2 = 1/12, B4/4 = -1/120, B6/6 = 1/252, B8/8 = -1/240, B10/10 = 1/132, B12/12 = -691/32760
    result = result - (1.0 / 12.0) * inv
    inv = inv / z2
    result = result + (1.0 / 120.0) * inv
    inv = inv / z2
    result = result - (1.0 / 252.0) * inv
    inv = inv / z2
    result = result + (1.0 / 240.0) * inv
    inv = inv / z2
    result = result - (1.0 / 132.0) * inv
    inv = inv / z2
    result = result + (691.0 / 32760.0) * inv
    # cumsum along the block
    result = tl.cumsum(result, axis=0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (1,)
        _digamma_cumsum_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
