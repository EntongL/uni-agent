import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, scalar, N, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    mask = idx < N
    vals = tl.load(X + idx, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Simple selection sort: repeatedly find min and place it
    # Handle duplicates by tracking removed count per value using a
    # decrementing approach: subtract the min from a "budget"
    result = tl.zeros([BLOCK], dtype=vals.dtype)
    work = vals.clone()
    for i in range(N):
        cur_min = tl.min(work)
        result = tl.where(idx == i, cur_min, result)
        # Remove exactly one occurrence of cur_min
        # Set the element at the argmin position to inf
        # argmin: first index where work == cur_min
        is_min = (work == cur_min)
        # We need to zero out only the first occurrence.
        # Trick: use a running sum to identify the first occurrence
        # cumsum of is_min gives 1 at first occurrence, 2 at second, etc.
        # But tl doesn't have cumsum in all versions. Alternative:
        # Set all occurrences to inf, but that's wrong for duplicates.
        # Better: track a "removed" counter. For each value, we remove one at a time.
        # Since we always remove the global min, and we remove one per iteration,
        # we can just set ALL occurrences to inf and it works IF we process in order.
        # Wait - that's wrong. If we have [11, 11, 13], after removing first 11,
        # we'd remove both 11s.
        # Correct approach: use the index to break ties.
        # Add index * tiny_eps to make each element unique for comparison purposes.
        # But we already loaded vals. Let's use a different strategy:
        # Multiply by a large number and add index to create unique keys.
        # Actually, let's just use the fact that for small N (6 elements),
        # we can do a full O(N^2) sort with explicit index tracking.
        # Set work at the minimum index to inf.
        # Find min index: the smallest idx where work == cur_min
        min_idx_val = tl.min(tl.where(is_min, idx, BLOCK))
        work = tl.where(idx == min_idx_val, float('inf'), work)
    tl.store(Out + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        block = 16
        while block < n:
            block *= 2
        _add_sort_kernel[(1,)](x, out, self.scalar, n, BLOCK=block)
        return out
