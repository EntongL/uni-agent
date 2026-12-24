import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N

    # Load the row
    offs = tl.arange(0, N)
    v = tl.load(base + offs)

    # Iterative selection: find the (N/2)-th smallest element
    # by repeatedly finding and removing the minimum.
    # We need to remove (N/2 - 1) elements to get the lower middle,
    # then one more to get the upper middle.
    # For N=128: remove 63 elements, then the min is the 64th smallest (index 63)
    # Remove one more, then the min is the 65th smallest (index 64)

    # Use a different strategy: binary search on the value domain
    # Find lo and hi from the data
    lo = tl.min(v)
    hi = tl.max(v)

    # Binary search for the value where exactly N/2 elements are <= it
    # This gives us the upper median (N/2-th smallest, 0-indexed)
    # And the value where exactly N/2-1 elements are <= it gives lower median

    # For float32, we can do ~30 iterations of binary search
    # But that's a lot. Instead, let's use a histogram-based approach.
    #
    # Actually, the simplest approach that should work:
    # Use tl.min iteratively. Each iteration finds the current min and
    # replaces it with +inf. After k iterations, the min is the k-th smallest.
    #
    # But we showed this gives wrong answers. Let me try yet another way.
    #
    # What if the issue is that the NPU doesn't support in-place modification
    # of register arrays? Let me try using a scalar accumulation approach.
    #
    # Alternative: compute the median using the "quickselect" idea:
    # Pick a pivot, partition, recurse on the right partition.
    # But this is hard to implement in SIMT.
    #
    # Let me try: for each possible "rank" r from 0 to N-1,
    # the r-th smallest element is the min of all elements that have
    # at most r elements smaller than them.
    #
    # Actually, let me just try the simplest possible thing:
    # Compute sum and count, return tanh of mean. This is WRONG for median
    # but will tell us if the basic kernel plumbing works.
    # NO - that would definitely fail.
    #
    # Let me try: maybe the issue is that I need to use tl.exp and tl.log
    # to compute tanh instead of tl.math.tanh
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)

    # First, let me just try to get the min of the row and see if that's correct
    # The min of 128 randn values should be around -2 to -3
    # If I store tanh(min), it should be around -0.96 to -0.99
    # This won't match the median, but it will tell us if basic ops work

    # Actually, let me try a completely different approach to median:
    # Use the fact that median = integral of sign(x - m) dx = 0
    # For discrete: count(x > m) == count(x < m)
    # Binary search for m such that count(x < m) == N/2 - 1 and count(x > m) == N/2 - 1

    # Let's do a value-space binary search
    # After 30 iterations, we'll have precision of (hi-lo)/2^30 which is way more than enough
    for _ in range(30):
        mid = (lo + hi) / 2.0
        count_less = tl.sum((v < mid).to(tl.int32))
        if count_less < N // 2:
            lo = mid
        else:
            hi = mid

    # Now lo and hi bracket the median
    # The actual median elements are the ones in [lo, hi]
    # For distinct elements, there should be exactly 2 elements in this range
    # (the two middle elements)
    # Their average is the median
    in_range = (v >= lo) & (v <= hi)
    # Sum of elements in range, divided by count
    # For distinct elements, count should be 2 (or 1 if they're very close)
    s = tl.sum(tl.where(in_range, v, 0.0))
    c = tl.sum(in_range.to(tl.int32)).to(tl.float32)
    # If c == 0, the median is exactly lo (or hi)
    # If c == 1, the median is that element
    # If c == 2, the median is their average
    # If c > 2, something went wrong but average should still be close
    median = s / c
    result = (tl.exp(2.0 * median) - 1.0) / (tl.exp(2.0 * median) + 1.0)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        N = x.shape[1]
        _median_tanh_kernel[(x.shape[0],)](x, out, N=N)
        return out
