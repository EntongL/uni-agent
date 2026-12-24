import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, numel, scalar, BLOCK: tl.constexpr):
    # Load all values into a register, add scalar, sort, store.
    offs = tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Selection sort: repeatedly extract the minimum, removing one occurrence at a time.
    # To handle duplicates, we track a "removed" count per position.
    result = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    remaining = vals
    removed_count = tl.zeros((BLOCK,), dtype=tl.int32)
    for k in range(BLOCK):
        m = tl.min(remaining)
        result = tl.where(offs == k, m, result)
        # Find the first index where remaining == m and remove only that one.
        # Use a running minimum of indices to pick the first match.
        is_match = (remaining == m).to(tl.int32)
        # Pick the smallest index that matches
        first_match_idx = tl.min(tl.where(is_match == 1, offs, BLOCK))
        # Remove only at that index
        remaining = tl.where(offs == first_match_idx, float('inf'), remaining)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        numel = x.numel()
        BLOCK = 1
        while BLOCK < numel:
            BLOCK *= 2
        out = torch.empty(numel, dtype=x.dtype, device=x.device)
        _add_sort_kernel[(1,)](x, out, numel, self.scalar, BLOCK=BLOCK)
        return out
