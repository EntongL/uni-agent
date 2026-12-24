import torch
import triton
import triton.language as tl


@triton.jit
def _neg_nan_to_num_kernel(X, Y, n_elements, finfo_max, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    xneg = -x
    # nan_to_num defaults: nan->0, +inf->+finfo_max, -inf->-finfo_max.
    # Detect specials without inf literals / isnan (stripped Ascend Triton):
    #   NaN  : v != v
    #   +inf : v >  finfo_max  (nothing finite exceeds the largest finite)
    #   -inf : v < -finfo_max
    finfo_min = -finfo_max
    is_nan = xneg != xneg
    is_posinf = xneg > finfo_max
    is_neginf = xneg < finfo_min
    xneg = tl.where(is_nan, 0.0, xneg)
    xneg = tl.where(is_posinf, finfo_max, xneg)
    xneg = tl.where(is_neginf, finfo_min, xneg)
    out_ptr = Y + block_offset
    tl.store(out_ptr, xneg, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        finfo_max = float(torch.finfo(x.dtype).max)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_nan_to_num_kernel[grid](x, y, n_elements, finfo_max, BLOCK_SIZE=BLOCK_SIZE)
        return y
