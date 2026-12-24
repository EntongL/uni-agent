import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_nantonom_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # GELU exact (approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.70710678118654752440
    erf_val = tl.math.erf(x * inv_sqrt2)
    gelu = 0.5 * x * (1.0 + erf_val)
    # nan_to_num default: nan -> 0.0, posinf -> +max_finite, neginf -> -max_finite
    fmax = 3.4028234663852886e+38
    fmin = -3.4028234663852886e+38
    isnan = (gelu != gelu)
    out = tl.where(isnan, 0.0, gelu)
    out = tl.where(out == float('inf'), fmax, out)
    out = tl.where(out == float('-inf'), fmin, out)
    tl.store(Y + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_nantonom_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
