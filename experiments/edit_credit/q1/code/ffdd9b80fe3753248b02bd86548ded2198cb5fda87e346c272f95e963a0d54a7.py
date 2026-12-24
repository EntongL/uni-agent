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
    # Step 1: Reduce x to [1, 2) using psi(x) = psi(x-1) + 1/(x-1)
    # i.e., psi(original) = psi(reduced) + sum of 1/(x-1) terms
    correction = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for _ in range(0, 40):
        need = x >= 2.0
        correction = tl.where(need, correction + 1.0 / (x - 1.0), correction)
        x = tl.where(need, x - 1.0, x)
    # Now x is in [1, 2).
    # Step 2: Shift x up by 8 to get x8 in [9, 10) for asymptotic series.
    # psi(x) = psi(x+8) - sum_{k=0}^{7} 1/(x+k)
    x8 = x + 8.0
    corr2 = (1.0 / x
             + 1.0 / (x + 1.0)
             + 1.0 / (x + 2.0)
             + 1.0 / (x + 3.0)
             + 1.0 / (x + 4.0)
             + 1.0 / (x + 5.0)
             + 1.0 / (x + 6.0)
             + 1.0 / (x + 7.0))
    # Asymptotic series at x8 in [9, 10):
    # psi(x8) ~ log(x8) - 1/(2*x8) - B2/(2*x8^2) - B4/(4*x8^4) - B6/(6*x8^6)
    # B2=1/6, B4=-1/30, B6=1/42
    result = tl.log(x8) - 0.5 / x8
    inv_x8 = 1.0 / x8
    inv_x82 = inv_x8 * inv_x8
    result = result - (1.0 / 6.0) * inv_x82
    inv_x84 = inv_x82 * inv_x82
    result = result - (-1.0 / 30.0) * inv_x84
    inv_x86 = inv_x84 * inv_x82
    result = result - (1.0 / 42.0) * inv_x86
    # psi(x) = psi(x8) - corr2
    result = result - corr2
    # psi(original) = psi(x) + correction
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
