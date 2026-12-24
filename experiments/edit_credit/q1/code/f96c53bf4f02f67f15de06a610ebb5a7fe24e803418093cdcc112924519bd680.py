import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(x_ptr, out_ptr, num_rows, num_cols, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    if tl.program_id(0) != 0:
        return
    rows = tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    mask = (rows < num_rows)[:, None] & (cols < num_cols)[None, :]
    x = tl.load(x_ptr + rows[:, None] * num_cols + cols[None, :], mask=mask, other=0.0)
    xr = tl.where(x >= 0, tl.floor(x + 0.5), tl.ceil(x - 0.5))
    xr = tl.cumsum(xr, axis=0)
    tl.store(out_ptr + rows[:, None] * num_cols + cols[None, :], xr, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        BLOCK_ROWS = max(16, triton.next_power_of_2(num_rows))
        BLOCK_COLS = max(16, triton.next_power_of_2(num_cols))
        _round_cumsum_kernel[(256,)](x, out, num_rows, num_cols, BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS)
        return out
