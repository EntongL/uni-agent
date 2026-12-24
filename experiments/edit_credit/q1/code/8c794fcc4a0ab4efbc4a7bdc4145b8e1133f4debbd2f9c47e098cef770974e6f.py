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
    # Shift x up using the recurrence digamma(x) = digamma(x+1) - 1/x
    correction = tl.zeros_like(x)
    x_shifted = x
    for _ in tl.range(0, 16):
        small = x_shifted < 8.0
        correction = tl.where(small, correction + 1.0 / x_shifted, correction)
        x_shifted = tl.where(small, x_shifted + 1.0, x_shifted)
    inv = 1.0 / x_shifted
    inv2 = inv * inv
    # Asymptotic expansion of digamma for large x
    result = tl.log(x_shifted) - 0.5 * inv
    result = result - (1.0 / 12.0) * inv2
    result = result + (1.0 / 120.0) * inv2 * inv2
    result = result - (1.0 / 252.0) * inv2 * inv2 * inv2
    result = result + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2
    result = result - (5.0 / 660.0) * inv2 * inv2 * inv2 * inv2 * inv2
    result = result + (691.0 / 32760.0) * inv2 * inv2 * inv2 * inv2 * inv2 * inv2
    result = result - correction
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
