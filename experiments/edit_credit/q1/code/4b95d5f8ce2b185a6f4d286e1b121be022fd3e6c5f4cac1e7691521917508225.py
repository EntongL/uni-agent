import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(
    x_ptr, out_ptr, n_rows, n_cols, clamp_val, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    row0 = tl.program_id(0)
    row = row0 * BLOCK_ROWS
    cols = tl.arange(0, BLOCK_COLS)
    row_mask = (row + tl.arange(0, BLOCK_ROWS)) < n_rows
    col_mask = cols < n_cols
    mask = row_mask[:, None] & col_mask[None, :]
    x = tl.load(x_ptr + (row + tl.arange(0, BLOCK_ROWS))[:, None] * n_cols + cols[None, :], mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    x = x - tl.max(x, axis=1)[:, None]
    e = tl.exp(x)
    e = tl.where(mask, e, 0.0)
    out = e / tl.sum(e, axis=1)[:, None]
    tl.store(out_ptr + (row + tl.arange(0, BLOCK_ROWS))[:, None] * n_cols + cols[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK_COLS = triton.next_power_of_2(cols)
        BLOCK_ROWS = 8
        grid = ((rows + BLOCK_ROWS - 1) // BLOCK_ROWS,)
        _clamp_softmax_kernel[grid](
            x, out, rows, cols, self.clamp_val,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )
        return out
