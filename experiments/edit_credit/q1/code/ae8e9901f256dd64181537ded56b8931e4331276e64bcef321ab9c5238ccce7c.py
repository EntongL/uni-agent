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
    # Shift x up to a large value where the asymptotic series converges fast.
    # psi(x) = psi(x+n) - sum_{k=0}^{n-1} 1/(x+k)
    # Shift until x >= 8 (inputs are >= 1, so at most 7 steps).
    correction = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for _ in range(0, 16):
        need = x < 8.0
        correction = tl.where(need, correction + 1.0 / x, correction)
        x = tl.where(need, x + 1.0, x)
    # Now x >= 8. Asymptotic expansion:
    # psi(x) ~ log(x) - 1/(2x) - sum_{k=1} B_{2k}/(2k x^{2k})
    result = tl.log(x) - 0.5 / x
    inv_x2 = 1.0 / (x * x)
    term = inv_x2
    result = result - (1.0 / 6.0) * term
    term = term * inv_x2
    result = result - (-1.0 / 30.0) * term
    term = term * inv_x2
    result = result - (1.0 / 42.0) * term
    term = term * inv_x2
    result = result - (-1.0 / 30.0) * term
    result = result - correction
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
