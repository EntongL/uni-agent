import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, n, k, BLOCK: tl.constexpr):
    # x is (n, n) row-major. Apply tril (zero out upper triangle),
    # then take topk along dim=0 (columns), producing (k, n).
    # Each program handles one column j.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    mask = rows < n
    col = tl.load(x_ptr + rows * n + j, mask=mask, other=0.0)
    # apply tril: keep only i >= j (lower triangle incl diagonal), else 0
    col = tl.where(rows >= j, col, 0.0)
    # For topk with duplicate handling matching torch.topk behavior:
    # torch.topk returns values in descending order. For duplicates, it picks
    # lower indices first. We simulate this by adding a tiny decreasing epsilon
    # based on row index to break ties in favor of lower indices.
    # epsilon = (BLOCK - rows) * tiny_value, so lower rows get larger epsilon
    # This ensures that when two values are equal, the lower row is picked first.
    eps = (BLOCK - rows).to(tl.float32) * 1e-6
    col_tied = col + eps
    for kk in range(k):
        m = tl.max(col_tied)
        # The actual value is m - eps_at_argmax, but since eps is tiny,
        # we need to recover the original value.
        # Find which row achieved the max
        is_max = (col_tied == m)
        # Store the original value (without epsilon)
        # The original value = col_tied - eps for the max element
        # But we can just use col at that position
        min_idx = tl.min(tl.where(is_max, rows, BLOCK))
        # Load the original value at min_idx
        orig_val = tl.sum(tl.where(rows == min_idx, col, 0.0))
        tl.store(out_ptr + kk * n + j, orig_val)
        # Remove this element
        col_tied = tl.where(rows == min_idx, float('-inf'), col_tied)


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
