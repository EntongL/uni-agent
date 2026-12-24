import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, n, k, BLOCK: tl.constexpr):
    # Single program handles the entire n x n matrix.
    # Load full matrix, apply tril, then for each column do topk.
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    mask_2d = (rows < n) & (cols < n)
    # Load full matrix: x[i, j] is at x_ptr + i * n + j
    mat = tl.load(x_ptr + rows * n + cols, mask=mask_2d, other=0.0)
    # Apply tril: zero out upper triangle (i < j)
    mat = tl.where(rows[:, None] >= cols[None, :], mat, 0.0)
    # Now for each column j, find top-k values.
    # We process one column at a time in a loop.
    for j in range(n):
        # Extract column j: mat[i, j] for i in 0..n-1
        # In Triton, we can't do dynamic column extraction easily.
        # Instead, use a mask to select column j.
        col_mask = (cols == j) & (rows < n)
        # col_values = mat where cols == j, else -inf
        col_vals = tl.where(col_mask, mat, float('-inf'))
        # col_vals is still 2D [BLOCK, BLOCK], but only one column is active
        # Flatten by summing along cols axis (only one col is non-inf)
        # Actually, let's just work with the 2D tensor directly.
        # For topk: iteratively find max and remove.
        work = col_vals  # 2D [BLOCK, BLOCK]
        for kk in range(k):
            m = tl.max(work)
            # Store: out[kk, j] = m
            tl.store(out_ptr + kk * n + j, m)
            # Remove one occurrence: find the row with min index where work == m
            # work is 2D, but only column j is active
            is_max = (work == m) & (rows < n) & (cols == j)
            # Find min row
            row_candidates = tl.where(is_max, rows, BLOCK)
            # row_candidates is 2D [BLOCK, BLOCK], take min over all
            min_row = tl.min(row_candidates)
            # Remove that specific element
            work = tl.where((rows == min_row) & (cols == j), float('-inf'), work)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        n = x.shape[0]
        out = torch.empty((self.k, n), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(n)
        _tril_topk_kernel[(1,)](x, out, n, self.k, BLOCK=BLOCK)
        return out
