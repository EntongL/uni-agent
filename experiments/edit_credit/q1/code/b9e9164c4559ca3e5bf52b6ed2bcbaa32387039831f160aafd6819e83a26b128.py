import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, n, k, BLOCK: tl.constexpr):
    # x is (n, n) row-major. Apply tril (zero out upper triangle),
    # then take topk along dim=0 (columns), producing (k, n).
    # Each program handles one column j.
    # Since n is small (<= BLOCK), we load the entire column and sort it.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    mask = rows < n
    col = tl.load(x_ptr + rows * n + j, mask=mask, other=float('-inf'))
    # apply tril: keep only i >= j (lower triangle incl diagonal), else -inf
    # NOTE: torch.tril sets upper triangle to 0, but for topk purposes,
    # we need to match torch behavior exactly. torch.tril zeros upper triangle,
    # then topk includes those zeros. So we should use 0.0 not -inf.
    col = tl.where(rows >= j, col, 0.0)

    # Sort col in descending order using a simple insertion-sort-like approach.
    # For BLOCK elements, do BLOCK-1 passes.
    # In each pass i, find the max of col[i:] and swap it to position i.
    # But Triton doesn't support dynamic indexing well, so let's use a different approach.

    # Alternative: use the "select top-k by threshold" approach.
    # For k=3, n=5: find the 3rd largest value (threshold), then partition.
    # Actually, let's just do iterative max extraction but with a different
    # removal strategy that avoids the tl.min issue.

    # Strategy: encode value and index into a single sortable key.
    # key = value * BIG - index  (for descending sort, higher key = better)
    # BIG must be large enough that value differences dominate index differences.
    # For float32 values in range [-100, 100], BIG = 1e4 works.
    # But this loses precision. Instead, let's use a two-level comparison.

    # Actually, the simplest correct approach for small n:
    # Just do k iterations, each time finding max and removing by index.
    # The key insight: use tl.where with a running "removed" mask.

    removed = tl.zeros([BLOCK], dtype=tl.int32)
    for kk in range(k):
        # Mask out already-removed elements
        active = tl.where(removed == 0, col, float('-inf'))
        m = tl.max(active)
        tl.store(out_ptr + kk * n + j, m)
        # Find ALL rows where active == m, pick the smallest row
        # To pick smallest row: compute min of rows where active==m
        # Use a trick: for each row, if active==m, contribute row, else contribute BLOCK
        # Then take min
        candidates = tl.where((active == m) & (removed == 0), rows, BLOCK)
        min_row = tl.min(candidates)
        # Mark this row as removed
        removed = tl.where(rows == min_row, 1, removed)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        n = x.shape[0]
        out = torch.empty((self.k, n), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(n)
        _tril_topk_kernel[(n,)](x, out, n, self.k, BLOCK=BLOCK)
        return out
