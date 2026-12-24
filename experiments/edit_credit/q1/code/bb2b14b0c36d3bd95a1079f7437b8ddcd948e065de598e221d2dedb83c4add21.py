import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_nantnum_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    # exact GELU (nn.GELU default approximation='none'): 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = 1.4142135623730951
    y = 0.5 * x * (1.0 + tl.math.erf(x / sqrt2))
    # torch.nan_to_num defaults: nan->0, +inf->largest, -inf->smallest (finite dtype bounds approx by float max here)
    MAXF = 3.4028234663852886e38  # float32 max finite approx
    y = tl.where(tl.math.isnan(y), 0.0, y)
    y = tl.where(y == float('inf'), MAXF, y)
    y = tl.where(y == float('-inf'), -MAXF, y)
    tl.store(OUT + block_offset, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_nantnum_kernel[(grid,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
