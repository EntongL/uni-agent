import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def min_sigmoid_kernel(X, Out, N_ROWS, N_COLS, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_ROWS
    rows = row_start + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    row_mask = rows < N_ROWS
    col_mask = cols < N_COLS
    mask = row_mask[:, None] & col_mask[None, :]
    vals = tl.load(X + rows[:, None] * N_COLS + cols[None, :], mask=mask, other=float('inf'))
    result = tl.min(vals, axis=1)
    out_val = 1.0 / (1.0 + tl.exp(-result))
    tl.store(Out + rows, out_val, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        n_rows = x.shape[0]
        n_cols = self.in_features
        block_cols = max(16, triton.next_power_of_2(n_cols))
        block_rows = max(1, triton.next_power_of_2(n_rows))
        grid = ((n_rows + block_rows - 1) // block_rows,)
        min_sigmoid_kernel[grid](x, out, n_rows, n_cols, BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols)
        return out
