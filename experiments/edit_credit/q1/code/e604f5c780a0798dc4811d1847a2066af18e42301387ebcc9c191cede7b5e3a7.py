import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via Lanczos approximation
    # psi(z) for z > 0
    # Use series: psi(z) = ln(z) - 1/(2z) - sum_{k=1}^{N} B_{2k}/(2k z^k) ...
    # Simpler: use the identity psi(z) = -gamma + sum_{k=0}^{inf} (1/(k+1) - 1/(k+z))
    # For numerical stability use the asymptotic expansion for large z,
    # and recurrence to shift small z to larger values.
    # Recurrence: psi(z+1) = psi(z) + 1/z  =>  psi(z) = psi(z+n) - sum_{k=0}^{n-1} 1/(z+k)
    # Asymptotic: psi(z) ~ ln(z) - 1/(2z) - 1/(12z^2) + 1/(120z^4) - 1/(252z^6)
    # Shift z up by 8 to make asymptotic accurate
    z = x
    # recurrence: psi(z) = psi(z+8) - 1/z - 1/(z+1) - ... - 1/(z+7)
    shift = tl.zeros_like(z)
    for k in tl.range(0, 8):
        shift = shift + 1.0 / (z + k)
    z2 = z + 8.0
    # asymptotic expansion at z2
    inv = 1.0 / z2
    inv2 = inv * inv
    result = tl.log(z2) - 0.5 * inv - (1.0 / 12.0) * inv2
    inv4 = inv2 * inv2
    result = result + (1.0 / 120.0) * inv4
    inv6 = inv4 * inv2
    result = result - (1.0 / 252.0) * inv6
    result = result - shift
    tl.store(out_ptr + offs, result, mask=mask)


def _abs_digamma(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n_elements = x.numel()
    BLOCK_SIZE = 256
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _abs_digamma_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _abs_digamma(x)
