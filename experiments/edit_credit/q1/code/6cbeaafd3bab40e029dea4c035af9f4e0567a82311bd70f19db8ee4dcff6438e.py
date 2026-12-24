import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(x_ptr, out_ptr, num_rows, num_cols, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    pid = tl.program_id(0)
    nchunk = num_cols // BLOCK_COLS
    c0 = pid * BLOCK_COLS
    rows = tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    mask = (rows < num_rows)[:, None] & (cols < BLOCK_COLS)[None, :]
    carry = tl.zeros((BLOCK_ROWS,), dtype=x_ptr.dtype.element_ty)
    for k in range(0, nchunk):
        idx = c0 + k * BLOCK_COLS + cols
        x = tl.load(x_ptr + rows[:, None] * num_cols + idx[None, :], mask=mask, other=0.0)
        xr = tl.where(x >= 0, tl.floor(x + 0.5), tl.ceil(x - 0.5))
        xr = tl.cumsum(xr, axis=0)
        tl.store(out_ptr + rows[:, None] * num_cols + idx[None, :], xr + carry[:, None], mask=mask)
        carry += tl.sum(xr, axis=0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        BLOCK_ROWS = max(16, triton.next_power_of_2(num_rows))
        BLOCK_COLS = 64
        grid = (num_cols // BLOCK_COLS,)
        _round_cumsum_kernel[grid](x, out, num_rows, num_cols, BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS)
        return out
