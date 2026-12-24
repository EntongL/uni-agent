import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=0.0)

    # Compute the median via binary-search selection.
    # For N elements, the median is the (N // 2)-th smallest element (0-indexed).
    # For even N, torch.median returns the lower median (index N // 2 - 1)?
    # Actually torch.median for even N returns the average of the two middle
    # elements. For N=128 (even), median = (x[63] + x[64]) / 2 in sorted order.
    #
    # Strategy: find the k-th smallest where k = N // 2, and the (k-1)-th
    # smallest, then average them for even N.
    #
    # Simpler: use the "count how many elements are <= threshold" approach.
    # We'll find the median by iteratively narrowing the range.
    #
    # For a small N (128), we can do a selection in O(N log N) via repeated
    # min/max, but that's expensive in Triton. Instead, use the approach:
    #   median = min of elements where rank == N//2 (for odd N)
    # For even N: (element_at_rank_(N//2 - 1) + element_at_rank_(N//2)) / 2
    #
    # Efficient approach for small N: compute all pairwise comparisons to get
    # ranks. rank[i] = sum_j (vals[j] < vals[i]) + 0.5 * sum_j (vals[j] == vals[i])
    # Then the median element is the one with rank == N//2 (0-indexed).
    #
    # For N=128, this is a 128x128 comparison which is fine.

    # Compute rank of each element: number of elements strictly less than it
    # plus half the number of elements equal to it (to handle ties).
    # rank[i] = sum_j (vals[j] < vals[i])
    # For the median of even N: we need elements at positions N//2-1 and N//2.
    #
    # Alternative simpler approach: since N=128 is small, just do a sorting
    # network via repeated min/max. But that's 128 steps.
    #
    # Best approach for Triton: use the "threshold" method.
    # The k-th smallest element x_k satisfies: count(vals <= x_k) >= k+1
    # and count(vals < x_k) <= k.
    #
    # For our case, we can compute: for each element v, count how many elements
    # are <= v. The median is the element v where this count first reaches N//2+1
    # (for 0-indexed, the (N//2)-th smallest has count >= N//2+1).
    #
    # Actually, let's just use a direct approach that works for N=128:
    # Compute the sorted position of each element using pairwise comparison.

    # vals is (BLOCK_N,), we want rank of each element
    # diff[i,j] = vals[i] - vals[j], shape (BLOCK_N, BLOCK_N)
    # less[i,j] = 1 if vals[j] < vals[i] else 0
    # rank[i] = sum_j less[i,j]

    # This creates a BLOCK_N x BLOCK_N tensor which for 128 is 16384 elements - fine.
    vi = vals[:, None]  # (BLOCK_N, 1)
    vj = vals[None, :]  # (1, BLOCK_N)
    # less[i,j] = 1 if vj < vi, i.e., vals[j] < vals[i]
    less = tl.where(vj < vi, 1.0, 0.0)  # (BLOCK_N, BLOCK_N)
    # equal[i,j] = 1 if vj == vi
    equal = tl.where(vj == vi, 1.0, 0.0)
    # rank[i] = number of elements strictly less + 0.5 * number equal (for tie-breaking)
    rank = tl.sum(less, axis=1) + 0.5 * tl.sum(equal, axis=1) - 0.5  # (BLOCK_N,)
    # rank is now in [0, N-1] for unique elements, fractional for ties

    # For N=128 (even): median = average of elements at sorted positions 63 and 64
    # The element at sorted position p has rank == p (for unique elements)
    # For even N: k1 = N//2 - 1 = 63, k2 = N//2 = 64
    # We need vals[i] where rank[i] == k1 and vals[i] where rank[i] == k2

    # For odd N: k = N//2, median = vals[i] where rank[i] == k

    # General approach: find the element whose rank is closest to N//2 - 0.5
    # For even N=128: we want the average of rank 63 and rank 64 elements
    # For odd N=127: we want the rank 63 element

    # Let's handle it generally:
    # target_low = (N - 1) // 2   # for N=128: 63, for N=127: 63
    # target_high = N // 2        # for N=128: 64, for N=127: 63
    # If target_low == target_high (odd N): median = element at that rank
    # If target_low != target_high (even N): median = avg of elements at those ranks

    target_low = (N - 1) // 2
    target_high = N // 2

    # Find element at target_low rank
    mask_low = (rank == target_low) & mask
    val_low = tl.where(mask_low, vals, 0.0)
    # If multiple elements have the same rank (ties), sum and divide by count
    count_low = tl.sum(mask_low.to(tl.float32), axis=0)
    val_low = tl.sum(val_low, axis=0) / tl.maximum(count_low, 1.0)

    # Find element at target_high rank
    mask_high = (rank == target_high) & mask
    val_high = tl.where(mask_high, vals, 0.0)
    count_high = tl.sum(mask_high.to(tl.float32), axis=0)
    val_high = tl.sum(val_high, axis=0) / tl.maximum(count_high, 1.0)

    if target_low == target_high:
        median_val = val_low
    else:
        median_val = (val_low + val_high) / 2.0

    result = tl.math.tanh(median_val)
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
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _median_tanh_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
