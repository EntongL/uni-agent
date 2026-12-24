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

    # reflection for small x: psi(x) = psi(1-x) + pi/sin(pi*x)
    small = x < 0.5
    x_eff = tl.where(small, 1.0 - x, x)

    # shift up by recurrence so asymptotic series is accurate:
    # psi(z) = psi(z+N) - sum_{k=0}^{N-1} 1/(z+k)
    N = 12
    z = x_eff
    corr = tl.zeros_like(z)
    for k in tl.range(0, N):
        corr = corr + 1.0 / (z + k)
    z = z + N

    # asymptotic series for psi(z), z large
    inv = 1.0 / z
    inv2 = inv * inv
    result = tl.log(z) - 0.5 * inv
    result = result - (1.0 / 12.0) * inv2
    result = result + (1.0 / 120.0) * inv2 * inv2
    result = result - (1.0 / 252.0) * inv2 * inv2 * inv2
    result = result + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2
    result = result - corr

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
