import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n_elements, scalar, BLOCK: tl.constexpr):
    # Load all elements into a register block, add scalar, sort, store.
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Selection sort: for each position i, find the min of vals[i:] and swap.
    for i in tl.range(0, BLOCK - 1):
        # Consider only positions >= i and < n_elements
        search_mask = (tl.arange(0, BLOCK) >= i) & (tl.arange(0, BLOCK) < n_elements)
        # Find min value in the remaining portion
        candidate = tl.where(search_mask, vals, float('inf'))
        min_val = tl.min(candidate)
        # Find the index of the first occurrence of min_val in the remaining portion
        is_min_pos = (vals == min_val) & search_mask
        min_idx = tl.min(tl.where(is_min_pos, tl.arange(0, BLOCK), BLOCK))
        # Swap: put min_val at position i, put vals[i] at position min_idx
        vals_i = tl.where(tl.arange(0, BLOCK) == i, vals, 0)
        vals_i = tl.sum(vals_i)  # scalar: value currently at position i
        vals = tl.where(tl.arange(0, BLOCK) == i, min_val, vals)
        vals = tl.where(tl.arange(0, BLOCK) == min_idx, vals_i, vals)
    out_mask = offs < n_elements
    tl.store(out_ptr + offs, vals, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1
        while BLOCK < n_elements:
            BLOCK *= 2
        grid = (1,)
        _add_sort_kernel[grid](x, out, n_elements, self.scalar, BLOCK=BLOCK)
        return out
