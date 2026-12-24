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

    # digamma via reflection + asymptotic expansion
    # reflection: psi(x) = psi(1-x) + pi/sin(pi*x)
    small = x < 0.5
    x_eff = tl.where(small, 1.0 - x, x)

    # asymptotic series for psi(z), z large
    z = x_eff
    logz = tl.log(z)
    inv = 1.0 / z
    inv2 = inv * inv
    # psi(z) ~ log(z) - 1/(2z) - sum_{k=1} B_{2k}/(2k z^{2k})
    result = logz - 0.5 * inv
    result = result - (1.0 / 12.0) * inv2
    result = result + (1.0 / 120.0) * inv2 * inv2
    result = result - (1.0 / 252.0) * inv2 * inv2 * inv2
    result = result + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2
    result = result - (5.0 / 660.0) * inv2 * inv2 * inv2 * inv2 * inv2
    result = result + (691.0 / 32760.0) * inv2 * inv2 * inv2 * inv2 * inv2 * inv2

    # apply reflection for the small branch
    pi = 3.141592653589793
    pi_over_sin = pi / tl.sin(pi * x)
    result = tl.where(small, result + pi_over_sin, result)

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
