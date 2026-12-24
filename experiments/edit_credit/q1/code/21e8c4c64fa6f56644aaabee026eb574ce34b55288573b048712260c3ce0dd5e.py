import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n_elements, scalar, BLOCK: tl.constexpr):
    # Load all elements, add scalar, sort, store.
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf')) + scalar

    # Selection sort: iteratively extract minimum
    # Use a running output built via where
    result = tl.full([BLOCK], float('inf'), dtype=tl.float32)
    remaining = vals

    for i in range(0, BLOCK):
        m = tl.min(remaining)
        # put m at position i in result
        result = tl.where(offs == i, m, result)
        # remove one instance of m from remaining
        # find first index where remaining == m
        idx = tl.min(tl.where(remaining == m, offs, BLOCK))
        remaining = tl.where(offs == idx, float('inf'), remaining)

    tl.store(out_ptr + offs, result, mask=mask)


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
