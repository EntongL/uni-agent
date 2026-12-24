import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    a = tl.abs(x)

    # Digamma via series expansion:
    #   psi(z + n) = psi(z) + sum_{k=0}^{n-1} 1/(z + k)
    # For z < 0.5, shift up until z >= 0.5, then use asymptotic expansion.
    z = a
    shift_sum = tl.zeros_like(z)
    # Shift while z < 0.5 (up to a bounded number of steps)
    for _ in tl.static_range(20):
        cond = z < 0.5
        shift_sum += tl.where(cond, 1.0 / z, 0.0)
        z = tl.where(cond, z + 1.0, z)

    # Asymptotic expansion for psi(z), z >= 0.5:
    #   psi(z) ~ ln(z) - 1/(2z) - sum_{k=1}^{n} B_{2k} / (2k * z^{2k})
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    # Bernoulli-based coefficients: B2/2=1/6, B4/4=-1/30, B6/6=1/42,
    # B8/8=-1/30, B10/10=5/66, B12/12=-691/2730
    series = (1.0 / 6.0
              - inv_z2 / 30.0
              + inv_z2 * inv_z2 / 42.0
              - inv_z2 * inv_z2 * inv_z2 / 30.0
              + 5.0 * inv_z2 * inv_z2 * inv_z2 * inv_z2 / 66.0
              - 691.0 * inv_z2 * inv_z2 * inv_z2 * inv_z2 * inv_z2 / 2730.0)
    result = tl.log(z) - 0.5 * inv_z - series - shift_sum

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
