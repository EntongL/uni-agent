import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n_elements, scalar, BLOCK: tl.constexpr):
    # Each program handles the whole flattened tensor.
    # Load all elements (padded to BLOCK), add scalar, then sort.
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Simple sort via repeated min-extraction (selection sort over the block)
    # n_elements is small; do an insertion-sort style using tl operations.
    # We'll use a bitonic-like approach: just do selection sort.
    # For small n, iterate and find min each time.
    # Since BLOCK is a compile-time constant and n_elements is small,
    # we unroll a selection sort.
    # Store back in sorted order.
    for i in range(0, BLOCK):
        # find the index of the minimum among remaining elements
        remaining_mask = (offs >= i) & (offs < n_elements)
        # set already-placed positions to inf so they aren't picked
        current_vals = tl.where(remaining_mask, vals, float('inf'))
        min_val = tl.min(current_vals)
        # find first index where vals == min_val and offs >= i
        is_min = (vals == min_val) & (offs >= i) & (offs < n_elements)
        # place min_val at position i
        vals = tl.where(offs == i, min_val, vals)
        # remove the picked element (set to inf)
        picked_idx = tl.min(tl.where(is_min, offs, BLOCK))
        vals = tl.where(offs == picked_idx, float('inf'), vals)
    out_mask = offs < n_elements
    tl.store(out_ptr + offs, vals, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        # BLOCK must be >= n_elements and a power of 2
        BLOCK = 1
        while BLOCK < n_elements:
            BLOCK *= 2
        grid = (1,)
        _add_sort_kernel[grid](x, out, n_elements, self.scalar, BLOCK=BLOCK)
        return out
