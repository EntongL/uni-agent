import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    vals = tl.math.erf(vals)
    # Bitonic sort for BLOCK=128.
    # We sort vals and track original indices alongside.
    # Represent each element as (value, original_index) and sort by value.
    # Bitonic sort network: O(log^2 N) stages.
    # For N=128: log2(128)=7, so 7*8/2 = 28 merge stages.
    # Each stage: for a given size k and direction, compare-exchange pairs.
    # We'll implement using the standard bitonic sort pattern.
    #
    # Approach: use a loop over bitonic merge steps.
    # Standard bitonic sort for size N:
    # for k in 2, 4, 8, ..., N:
    #   for j in log2(k)-1, log2(k)-2, ..., 0:
    #     for each element i:
    #       partner = i XOR (2^j)
    #       if (i & k) == 0: sort ascending (i < partner -> keep order)
    #       else: sort descending
    #
    # In Triton, we do this with shifts and where.
    # vals is a vector of BLOCK elements. We need compare-exchange along bit positions.
    #
    # For bit position j, partner of index i is i ^ (1<<j).
    # We can compute: for the vector, element at position i exchanges with element at position i^(1<<j).
    # This is a permutation. In Triton we can do:
    #   other = vals with elements permuted by XOR (1<<j)
    #   Then compare and swap.
    #
    # Permutation by XOR: we can use tl.where with reshaping, but it's complex.
    # Alternative: use a simpler O(N^2) approach but with smaller intermediates.
    #
    # Since N=128, let's do selection sort but process in chunks to avoid large intermediates.
    # Actually, let's try a different approach: use the fact that we can do
    # incremental min-finding with scalar operations.

    # Selection sort: for each output position i, find the min of remaining elements.
    # To avoid (BLOCK,BLOCK) intermediates, we do it iteratively with scalar min.
    # But tl.min over a masked vector is O(BLOCK) per step, and we do N steps = O(N^2) total.
    # The issue is tracking which elements are "used".

    # Alternative: since N=128 is small, use a simple insertion-sort-like approach
    # where we build the sorted array one element at a time.
    # For each position p in 0..N-1:
    #   find the index of the minimum among unused elements
    #   place it at position p

    # Track unused via a boolean vector.
    # used = zeros(BLOCK)  -- but tl.zeros should work
    used = tl.zeros((BLOCK,), dtype=tl.int32)
    for p in tl.range(0, N):
        # candidate = vals where not used, else +inf
        candidate = tl.where(used == 0, vals, float('inf'))
        min_val = tl.min(candidate)
        # find first index achieving min_val among unused
        is_min = (candidate == min_val) & (used == 0)
        # min_idx = index of first True in is_min
        # Use: min_idx = min of cols where is_min, else BLOCK
        min_idx = tl.min(tl.where(is_min, cols, BLOCK))
        # store result
        out_val = tl.where(cols == p, min_val, 0.0)
        out_idx = tl.where(cols == p, min_idx, 0)
        tl.store(out_ptr + row * N + p, min_val)
        tl.store(idx_ptr + row * N + p, min_idx)
        # mark used
        used = tl.where(cols == min_idx, 1, used)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((rows, N), device=x.device, dtype=torch.int32)
        _erf_sort_kernel[(rows,)](x, out, idx, N, BLOCK=N)
        return out, idx
