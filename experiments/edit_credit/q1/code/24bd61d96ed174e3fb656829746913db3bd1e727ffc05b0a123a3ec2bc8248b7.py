import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n_elements, scalar, BLOCK: tl.constexpr):
    # Load all elements (padded) and add scalar
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    x = x + scalar
    # Sort via repeated min-extraction (stable enough for correctness)
    # We do a simple selection sort in-register: repeatedly find min and its index
    # For small n this is fine. Use a loop of n iterations.
    result = tl.zeros([BLOCK], dtype=x.dtype)
    remaining = x
    for i in range(0, BLOCK):
        m = tl.min(remaining)
        # place m at position i
        result = tl.where(offs == i, m, result)
        # remove one occurrence of m: set the first index where remaining==m to inf
        is_min = (remaining == m)
        # find first index of is_min
        first_idx = tl.min(tl.where(is_min, offs, BLOCK))
        remaining = tl.where(offs == first_idx, float('inf'), remaining)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        # next power of two >= n_elements, min 1
        BLOCK = 1
        while BLOCK < n_elements:
            BLOCK *= 2
        _add_sort_kernel[(1,)](
            x, out, n_elements, self.scalar, BLOCK=BLOCK,
        )
        return out
