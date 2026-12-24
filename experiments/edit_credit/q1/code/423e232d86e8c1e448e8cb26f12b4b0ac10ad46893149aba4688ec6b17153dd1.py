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
    # Reduce x to [1, 2) using psi(x) = psi(x-1) + 1/(x-1)
    correction = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for _ in range(0, 40):
        need = x >= 2.0
        correction = tl.where(need, correction + 1.0 / (x - 1.0), correction)
        x = tl.where(need, x - 1.0, x)
    # Now x is in [1, 2).
    # Use the series: psi(x) = -gamma + sum_{k=0}^{N} (1/(k+1) - 1/(k+x))
    # Convergence: term k ~ 1/(k+1) - 1/(k+x) = (x-1)/((k+1)(k+x)) ~ (x-1)/k^2
    # For x in [1,2), x-1 in [0,1), so remainder after N terms ~ 1/(N*(N+1)) ~ 1/N^2
    # For N=500: remainder ~ 4e-6, well within tolerance.
    EULER_GAMMA = 0.5772156649015329
    result = -EULER_GAMMA
    k = 0.0
    for _ in range(0, 500):
        result = result + 1.0 / (k + 1.0) - 1.0 / (k + x)
        k = k + 1.0
    result = result + correction
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
