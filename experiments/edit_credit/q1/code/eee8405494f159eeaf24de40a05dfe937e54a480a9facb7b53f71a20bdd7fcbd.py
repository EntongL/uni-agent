import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, in_features, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features
    cols = tl.arange(0, BLOCK_N)
    vals = tl.load(base + cols)

    # N=128, even. torch.median returns average of two middle values.
    # Middle values at sorted positions 63 and 64 (0-indexed).
    #
    # Different approach: use iterative min extraction.
    # Extract the 64 smallest values, the max of those is the lower middle.
    # Extract the 64 largest values, the min of those is the upper middle.
    #
    # For the lower middle (64th smallest, 0-indexed position 63):
    #   It's the max of the 64 smallest elements.
    #   Equivalently: it's the smallest value v such that count(x <= v) >= 64.
    #
    # For the upper middle (65th smallest, 0-indexed position 64):
    #   It's the min of the 65 largest elements.
    #   Equivalently: it's the largest value v such that count(x >= v) >= 64.
    #
    # Let's use a threshold approach:
    # lower_mid = max of elements in the lower half
    # upper_mid = min of elements in the upper half
    #
    # To find lower_mid: it's the value v where exactly 63 elements are < v and 64 elements are <= v
    # For distinct values: it's the value where 63 elements are < v.
    #
    # To find upper_mid: it's the value v where exactly 64 elements are < v and 63 elements are > v
    # For distinct values: it's the value where 64 elements are < v.
    #
    # So: lower_mid has rank 63, upper_mid has rank 64 (0-indexed, rank = count of elements strictly less)
    #
    # Let me try a completely different computation strategy.
    # Instead of O(N^2) comparison, use a "folding" approach:
    # Split into two halves of 64, find which elements from each half end up in the lower/upper median.
    #
    # Actually, let me just try: maybe the issue is that I need to use >= instead of <
    # or the rank is computed differently.
    #
    # Let me try: rank[i] = count of elements <= vals[i] (not strictly less)
    # Then for distinct values, rank[i] = (number strictly less) + 1
    # The 64th smallest has rank 64 (1-indexed count of <=), i.e., 64 elements are <= it.
    # The 65th smallest has rank 65.

    v_col = vals[:, None]  # [128, 1]
    v_row = vals[None, :]  # [1, 128]

    # Count elements <= vals[i]: (v_row <= v_col)
    le_count = tl.sum((v_row <= v_col).to(tl.int32), axis=1)  # [128]
    # le_count[i] = number of elements <= vals[i]
    # For distinct values, the k-th smallest (1-indexed) has le_count == k
    # 64th smallest: le_count == 64
    # 65th smallest: le_count == 65

    n = in_features
    half = n // 2  # 64

    lower_sel = tl.where(le_count == half, vals, float('-inf'))
    upper_sel = tl.where(le_count == half + 1, vals, float('-inf'))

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
