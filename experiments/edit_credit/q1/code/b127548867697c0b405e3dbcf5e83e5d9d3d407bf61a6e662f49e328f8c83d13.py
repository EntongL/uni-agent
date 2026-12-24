import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(v):
    # Abramowitz & Stegun 7.1.26 polynomial approximation of erf(v).
    # Canonical nested Horner form (max |err| ~5e-7), odd-symmetric.
    # Portable FMAs + exp only (no libm erf dependence).
    ax = tl.abs(v)
    a0 = 0.254829592
    a1 = -0.284496336
    a2 = 1.421413741
    a3 = -1.453152027
    a4 = 1.061405429
    pcoef = 0.3275911
    t = 1.0 / (1.0 + pcoef * ax)
    # P(t) = t*(a0 + t*(a1 + t*(a2 + t*(a3 + t*a4))))   [canonical A&S 7.1.26]
    poly = t * (a0 + t * (a1 + t * (a2 + t * (a3 + t * a4))))
    core = poly * tl.exp(-(ax * ax))
    body = 1.0 - core                # erf(|v|) for v >= 0
    neg_mask = v < 0.0
    val = tl.where(neg_mask, -body, body)
    val = tl.where(ax == 0.0, 0.0, val)
    return val


@triton.jit
def _gelu_nan_to_num_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=block_mask, other=0.0)

    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt_2 = 0.70710678118654752440
    x_gelu = 0.5 * x * (1.0 + _erf_approx(x * inv_sqrt_2))

    # torch.nan_to_num defaults: nan->0, posinf->FLT_MAX, neginf->-FLT_MAX
    FLT_MAX = 3.4028234663852886e38
    is_nan = (x_gelu != x_gelu)
    posinf_mask = (x_gelu > FLT_MAX)
    neginf_mask = (x_gelu < -FLT_MAX)
    out = tl.where(is_nan, 0.0, x_gelu)
    out = tl.where(posinf_mask, FLT_MAX, out)
    out = tl.where(neginf_mask, -FLT_MAX, out)

    tl.store(Y + block_offs, out, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_nan_to_num_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
