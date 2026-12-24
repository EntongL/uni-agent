import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    # Load the full row (N is small, e.g. 128)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=float('inf'))
    # Median: for even N, average of the two middle values.
    # Use sorting via repeated min/max is complex; instead compute median
    # by counting elements less than / greater than each candidate.
    # Simpler: since N is fixed and small, sort using a selection approach.
    # We'll compute median by finding the k-th smallest where k = N//2.
    # For even N, median = (k-th smallest + (k+1)-th smallest) / 2
    # Use a simple approach: iterate to find order statistics.
    # For small N, we can do a full sort via bitonic-like or just use
    # the fact that we can compute median as:
    # median = sum of all elements below median threshold...
    # Actually simplest correct approach for small N: use tl.sort if available,
    # otherwise do selection.
    # Let's do: for each element, count how many are <= it and how many are >= it.
    # The median elements are those where count_less < N/2 and count_greater < N/2.
    # For even N: two middle elements. For odd N: one middle element.
    # Simpler: just do a sorting network via repeated passes.
    # For N=128, let's use a different approach:
    # Compute median by: sort the values using tl's capabilities.
    # Triton doesn't have tl.sort, so we'll use a selection-based approach.
    # For small N, we can find min N/2 times and max N/2 times.
    # But that's O(N^2). For N=128 that's 16384 ops per row, fine for 64 rows.

    # Actually, let's use a simpler approach:
    # median of even N = (min_of_upper_half + max_of_lower_half) / 2
    # where lower_half = N/2 smallest elements, upper_half = N/2 largest elements
    # max_of_lower_half = the N/2-th smallest element
    # min_of_upper_half = the (N/2+1)-th smallest element

    # For small N, let's just do a full sort using a simple approach:
    # Repeatedly find the min and remove it (set to inf), N/2 times for lower half.
    # Then the last min found is the N/2-th smallest.
    # Similarly for upper half, repeatedly find max and set to -inf.

    # For N=128, N/2 = 64 iterations. Each iteration is O(N) = O(128).
    # Total: 64 * 128 * 2 = 16384 operations. Fine.

    # Find the 64th smallest (0-indexed: 63rd) and 65th smallest (0-indexed: 64th)
    # for N=128 (even).
    # Generalize: for N elements, median = (k-th + (k+1)-th smallest) / 2 where k = N//2 - 1 (0-indexed)
    # i.e., indices N//2-1 and N//2 (0-indexed) for even N.
    # For odd N: index N//2 (0-indexed).

    # Let's use a different strategy that's easier in Triton:
    # Compute the median using the formula:
    # median = (1/N) * sum over all pairs... no that's mean.

    # OK let's just do selection. Find k-th smallest by repeated min extraction.
    # We need the (N//2)-th smallest (1-indexed) and for even N also (N//2+1)-th.

    # For efficiency, let's do:
    # lower_median: extract min N//2 times, keep track of last extracted
    # upper_median: extract max N//2 times, keep track of last extracted
    # For even N: median = (lower_median + upper_median) / 2
    # For odd N: median = lower_median (which equals upper_median)

    half = N // 2

    # Find half-th smallest (1-indexed) by extracting min half times
    vals_work = vals
    kth_smallest = tl.zeros((), dtype=vals_work.dtype)
    for i in range(half):
        kth_smallest = tl.min(vals_work)
        # Remove the min by setting all min positions to inf
        vals_work = tl.where(vals_work == kth_smallest, float('inf'), vals_work)

    # Find half-th largest (1-indexed) by extracting max half times
    vals_work2 = vals
    kth_largest = tl.zeros((), dtype=vals_work2.dtype)
    for i in range(half):
        kth_largest = tl.max(vals_work2)
        vals_work2 = tl.where(vals_work2 == kth_largest, float('-inf'), vals_work2)

    # For even N: median = (kth_smallest + kth_largest) / 2
    # For odd N: kth_smallest == kth_largest, so same formula works
    median = (kth_smallest + kth_largest) / 2.0
    result = tl.math.tanh(median)
    tl.store(Out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        N = x.shape[1]
        # Next power of 2 for BLOCK_N
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _median_tanh_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
