import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=float('inf'))

    # Use 2D comparison to compute ranks.
    # vals is [BLOCK_N]. We want for each i: rank[i] = count of j where vals[j] < vals[i]
    # Create a 2D comparison: compare[:, None] vs compare[None, :]
    # In Triton, we can do this by reshaping.
    # Actually, Triton supports broadcasting on multi-dim tensors.
    # Let's reshape vals to [BLOCK_N, 1] and [1, BLOCK_N] for comparison.

    # vals_col: [BLOCK_N, 1], vals_row: [1, BLOCK_N]
    vals_col = vals[:, None]  # [BLOCK_N, 1]
    vals_row = vals[None, :]  # [1, BLOCK_N]

    # less_matrix[i, j] = 1 if vals[j] < vals[i], else 0
    # This means: for element i, count how many elements are less than it
    less_matrix = (vals_row < vals_col).to(tl.int32)  # [BLOCK_N, BLOCK_N]
    # less_matrix[i, j] = 1 if vals[j] < vals[i]
    # rank[i] = sum over j of less_matrix[i, j]
    ranks = tl.sum(less_matrix, axis=1)  # [BLOCK_N]

    # For even N=128: median = (element at rank 63 + element at rank 64) / 2
    # For the element with rank r, it's the (r+1)-th smallest (1-indexed)
    # We want the elements with rank = half-1 and rank = half (0-indexed ranks)
    half = N // 2

    # Find the value at rank half-1 (the half-th smallest, 1-indexed)
    # and the value at rank half (the (half+1)-th smallest, 1-indexed)
    # For distinct values, exactly one element has each rank.
    # val_at_rank_r = vals[i] where ranks[i] == r

    # For rank half-1:
    mask_lo = (ranks == half - 1)
    val_lo = tl.sum(tl.where(mask_lo, vals, 0.0))

    # For rank half:
    mask_hi = (ranks == half)
    val_hi = tl.sum(tl.where(mask_hi, vals, 0.0))

    median = (val_lo + val_hi) / 2.0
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
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _median_tanh_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
