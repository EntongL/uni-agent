import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(x_ptr, out_ptr, num_rows, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * BLOCK_ROWS
    if row_start >= num_rows:
        return
    rows = row_start + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    mask = rows < num_rows
    x = tl.load(x_ptr + rows[:, None] * BLOCK_COLS + cols[None, :], mask=mask[:, None], other=0.0)
    xr = tl.where(x >= 0, tl.floor(x + 0.5), tl.ceil(x - 0.5))
    xr = tl.cumsum(xr, axis=0)
    tl.store(out_ptr + rows[:, None] * BLOCK_COLS + cols[None, :], xr, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        BLOCK_ROWS = 16
        grid = ((num_rows + BLOCK_ROWS - 1) // BLOCK_ROWS,)
        _round_cumsum_kernel[grid](x, out, num_rows, BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=num_cols)
        return out
