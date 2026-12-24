import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1)
    base = x_ptr + row * n_cols
    # Load the whole row in tiles to compute max and sum
    col_off = cols * BLOCK + tl.arange(0, BLOCK)
    mask = col_off < n_cols
    row_data = tl.load(base + col_off, mask=mask, other=-float('inf'))
    # This kernel processes a single column tile; we need full row for softmax.
    # Instead, handle full row in one program when n_cols fits.
    # For generality, do a two-pass over the row using loop.
    pass


@triton.jit
def _softmax_full_row_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    # Pass 1: find max
    row_max = -float('inf')
    for start in range(0, n_cols, BLOCK):
        col_off = start + tl.arange(0, BLOCK)
        mask = col_off < n_cols
        vals = tl.load(base + col_off, mask=mask, other=-float('inf'))
        row_max = tl.maximum(row_max, tl.max(vals))
    # Pass 2: compute exp and sum
    total = 0.0
    for start in range(0, n_cols, BLOCK):
        col_off = start + tl.arange(0, BLOCK)
        mask = col_off < n_cols
        vals = tl.load(base + col_off, mask=mask, other=-float('inf'))
        exp_vals = tl.exp(vals - row_max)
        total += tl.sum(tl.where(mask, exp_vals, 0.0))
    # Pass 3: write normalized values
    for start in range(0, n_cols, BLOCK):
        col_off = start + tl.arange(0, BLOCK)
        mask = col_off < n_cols
        vals = tl.load(base + col_off, mask=mask, other=-float('inf'))
        exp_vals = tl.exp(vals - row_max) / total
        tl.store(out_ptr + row * n_cols + col_off, exp_vals, mask=mask)


@triton.jit
def _clone_softmax_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    # Each program handles one row
    row = tl.program_id(0)
    if row >= n_rows:
        return
    base = x_ptr + row * n_cols
    # Find max
    row_max = -float('inf')
    for start in range(0, n_cols, BLOCK):
        col_off = start + tl.arange(0, BLOCK)
        mask = col_off < n_cols
        vals = tl.load(base + col_off, mask=mask, other=-float('inf'))
        row_max = tl.maximum(row_max, tl.max(vals))
    # Compute sum of exp
    total = 0.0
    for start in range(0, n_cols, BLOCK):
        col_off = start + tl.arange(0, BLOCK)
        mask = col_off < n_cols
        vals = tl.load(base + col_off, mask=mask, other=-float('inf'))
        exp_vals = tl.exp(vals - row_max)
        total += tl.sum(tl.where(mask, exp_vals, 0.0))
    # Write result
    for start in range(0, n_cols, BLOCK):
        col_off = start + tl.arange(0, BLOCK)
        mask = col_off < n_cols
        vals = tl.load(base + col_off, mask=mask, other=-float('inf'))
        exp_vals = tl.exp(vals - row_max) / total
        tl.store(out_ptr + row * n_cols + col_off, exp_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        BLOCK = triton.next_power_of_2(n_cols)
        _clone_softmax_kernel[(n_rows,)](x, out, n_rows, n_cols, BLOCK=BLOCK)
        return out
