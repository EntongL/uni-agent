import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    vals = tl.load(base + tl.arange(0, BLOCK))

    # For even N=128: median = average of elements at index 63 and 64 after sorting.
    # We find the k-th smallest element using a selection approach:
    # Count how many elements are <= each element, then find the right one.
    # For median of even N: we need the (N//2)-th smallest (1-indexed), i.e., index N//2 - 1 and N//2.
    # Approach: for each element, count how many are strictly less, and how many equal.
    # An element at sorted position p satisfies: count_less <= p < count_less + count_equal.

    # We'll find the two middle order statistics.
    # For N=128 (even): we need elements at 0-indexed positions 63 and 64.

    # Method: compute rank of each element.
    # rank[i] = number of elements strictly less than vals[i]
    # For the median of even N, we need the element with rank in [N//2 - 1, N//2)
    # i.e., the smallest element whose rank >= N//2 - 1 ... this gets complex.

    # Simpler: iterative min-removal. Remove the min N//2 times to get the lower median,
    # then the next min is the upper median. But that's O(N^2) which is fine for N=128.

    # Actually, let's use a different approach:
    # For each position k, the k-th smallest can be found by:
    # count how many elements are < candidate, and how many == candidate.
    # But we don't know the candidate a priori.

    # Best approach for small fixed N: bubble-sort-like or use the fact that
    # median = min over all subsets of size N/2+1 of the max, but that's exponential.

    # Practical: do N//2 iterations of finding and removing the minimum.
    # After N//2 - 1 removals, the current min is the lower median (index N//2 - 1).
    # After N//2 removals, the current min is the upper median (index N//2).

    # For N=128: 64 iterations of finding min. Each iteration is O(N). Total O(N^2) = 16384 ops. Fine.

    # We'll track which elements have been "removed" using a mask.
    mask = tl.arange(0, BLOCK) < N  # all valid
    removed = tl.zeros([BLOCK], dtype=tl.int32)  # 0 = not removed

    # Find lower median: remove min (N//2 - 1) times, then the next min is lower median
    lower_median = tl.zeros([1], dtype=vals.dtype)
    upper_median = tl.zeros([1], dtype=vals.dtype)

    # We need to do this iteratively. Triton doesn't support dynamic loops well,
    # but we can unroll with a static range since N is known at compile time.
    # Actually, tl.static_range or just a for loop with constexpr bound.

    # Let's use a different strategy: since N=128 is small and fixed,
    # we can compute the median using the "count less than" approach.
    # For each element vals[i], compute:
    #   less_i = sum_j (vals[j] < vals[i])
    #   eq_i = sum_j (vals[j] == vals[i])
    # The sorted position of vals[i] is in [less_i, less_i + eq_i - 1]
    # For the lower median (position N//2 - 1 = 63):
    #   we need vals[i] such that less_i <= 63 < less_i + eq_i
    # For the upper median (position N//2 = 64):
    #   we need vals[i] such that less_i <= 64 < less_i + eq_i

    # Compute less and eq for all elements: O(N^2) comparisons
    # less[i] = sum over j of (vals[j] < vals[i])
    # This is a N x N comparison matrix. For N=128, that's 16384 comparisons.

    # In Triton, we can do this with broadcasting:
    # vals_col = vals[:, None]  # (BLOCK, 1)
    # vals_row = vals[None, :]  # (1, BLOCK)
    # less_matrix = (vals_row < vals_col).to(tl.int32)  # (BLOCK, BLOCK)
    # less_counts = tl.sum(less_matrix, axis=1)  # (BLOCK,)

    # But BLOCK x BLOCK = 128 x 128 = 16384 elements. Should be fine.

    vals_col = vals[:, None]
    vals_row = vals[None, :]
    less_matrix = (vals_row < vals_col).to(tl.int32)
    less_counts = tl.sum(less_matrix, axis=1)

    eq_matrix = (vals_row == vals_col).to(tl.int32)
    eq_counts = tl.sum(eq_matrix, axis=1)

    # For lower median at position 63 (0-indexed):
    # Find element where less_counts[i] <= 63 < less_counts[i] + eq_counts[i]
    lower_target = N // 2 - 1  # 63
    upper_target = N // 2      # 64

    lower_mask = (less_counts <= lower_target) & (lower_target < less_counts + eq_counts)
    upper_mask = (less_counts <= upper_target) & (upper_target < less_counts + eq_counts)

    lower_median = tl.sum(tl.where(lower_mask, vals, 0.0))
    upper_median = tl.sum(tl.where(upper_mask, vals, 0.0))

    median = (lower_median + upper_median) * 0.5
    result = tl.math.tanh(median)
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
        _median_tanh_kernel[(x.shape[0],)](x, out, N, BLOCK=N)
        return out
