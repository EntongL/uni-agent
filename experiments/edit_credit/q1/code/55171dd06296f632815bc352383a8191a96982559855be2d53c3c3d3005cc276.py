import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, in_features, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features
    cols = tl.arange(0, BLOCK_N)
    vals = tl.load(base + cols)

    # Use a selection network approach for median of 128 elements.
    # Split into 4 groups of 32, find median of each group, then combine.
    # Actually, let's use a simpler approach:
    # For the median of 128 elements, we need the 64th and 65th order statistics.
    #
    # Approach: Use a "bitonic merge" style selection.
    # Step 1: Split into two halves of 64.
    # Step 2: Find the max of the lower 64 and min of the upper 64.
    # But we don't know which elements go where.
    #
    # Alternative: Use the "median of medians" style partition.
    #
    # Let me try the simplest possible correct approach:
    # Compute all pairwise comparisons but in a memory-efficient way.
    # Process 32 elements at a time.

    # Process in chunks of 32 to avoid 128x128 matrix
    # For each element, count how many of the 128 elements are less than it.
    # Do this in 4 chunks of 32.

    count_less = tl.zeros([BLOCK_N], dtype=tl.int32)

    for chunk in range(4):
        chunk_start = chunk * 32
        chunk_cols = chunk_start + tl.arange(0, 32)
        chunk_vals = tl.load(base + chunk_cols)  # [32]
        # For each of the 128 elements, count how many in this chunk are less
        # vals is [128], chunk_vals is [32]
        # comparison: vals[:, None] > chunk_vals[None, :] -> [128, 32]
        cmp = (vals[:, None] > chunk_vals[None, :]).to(tl.int32)  # [128, 32]
        count_less += tl.sum(cmp, axis=1)  # [128]

    # count_less[i] = number of elements strictly less than vals[i]
    # For distinct values, this is the 0-indexed rank.
    # 64th smallest (1-indexed) has rank 63.
    # 65th smallest (1-indexed) has rank 64.

    half = 64
    lower_sel = tl.where(count_less == half - 1, vals, float('-inf'))
    upper_sel = tl.where(count_less == half, vals, float('-inf'))

    lower = tl.max(lower_sel)
    upper = tl.max(upper_sel)

    median = (lower + upper) / 2.0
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
        grid = (x.shape[0],)
        _median_tanh_kernel[grid](x, out, self.in_features, BLOCK_N=128)
        return out
