import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, n, k, BLOCK: tl.constexpr):
    # Each program handles one column j.
    # Load the column, apply tril masking, find top-k largest values.
    # Store results in out[kk, j] for kk in 0..k-1.
    # Zero-fill the rest of the output buffer for this column.

    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)

    # Zero-fill the entire output column (n rows)
    out_rows = tl.arange(0, BLOCK)
    tl.store(out_ptr + out_rows * n + j, tl.zeros([BLOCK], dtype=tl.float32),
             mask=out_rows < n)

    # Load column j
    col_raw = tl.load(x_ptr + rows * n + j, mask=rows < n, other=0.0)

    # Apply tril: rows < j get 0.0, rows >= j keep original
    # Padding rows (>= n) get -inf so they're never selected
    col = tl.where(rows < n, tl.where(rows >= j, col_raw, 0.0), float('-inf'))

    # Find top-k via iterative max selection
    selected_mask = tl.zeros([BLOCK], dtype=tl.int32)

    for kk in range(k):
        active = tl.where(selected_mask == 0, col, float('-inf'))
        m = tl.max(active)
        tl.store(out_ptr + kk * n + j, m)
        # Select smallest row index among those with value == m
        idx_vec = tl.where(active == m, rows, BLOCK)
        min_idx = tl.min(idx_vec)
        selected_mask = tl.where(rows == min_idx, 1, selected_mask)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        n = x.shape[0]
        out = torch.zeros((self.k, n), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(n)
        _tril_topk_kernel[(n,)](x, out, n, self.k, BLOCK=BLOCK)
        return out
