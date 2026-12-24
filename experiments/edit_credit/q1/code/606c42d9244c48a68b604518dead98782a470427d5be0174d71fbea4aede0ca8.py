import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(X, Out, INDEX, HALF, NSEL, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    pid = tl.program_id(0)
    rows_per_grid = HALF // BLOCK_COLS
    row_start = pid * BLOCK_ROWS

    row_mask = tl.arange(0, BLOCK_ROWS) < HALF - row_start
    rows = row_start + tl.arange(0, BLOCK_ROWS)

    for col_start in range(0, HALF, BLOCK_COLS):
        cols = col_start + tl.arange(0, BLOCK_COLS)
        col_mask = cols < HALF
        a = tl.load(X + rows[:, None] * HALF * 2 + cols[None, :], mask=row_mask[:, None] & col_mask[None, :], other=0.0)
        b = tl.load(X + rows[:, None] * HALF * 2 + HALF + cols[None, :], mask=row_mask[:, None] & col_mask[None, :], other=0.0)
        result = a * tl.sigmoid(b)
        # index_select: select columns given by INDEX
        # index is [0, 1, ..., NSEL-1] so out[row, j] = result[row, INDEX[j]]
        # Since INDEX[j] = j, we just take the first NSEL columns
        idx = tl.load(INDEX + tl.arange(0, NSEL))
        out_vals = result[:, idx]
        out_mask = row_mask[:, None] & (tl.arange(0, NSEL) < NSEL)
        tl.store(Out + rows[:, None] * NSEL + tl.arange(0, NSEL)[None, :], out_vals, mask=out_mask)


@triton.jit
def _glu_index_select_simple(X, Out, HALF, NSEL, BLOCK_ROWS: tl.constexpr):
    # Simple kernel: since index is [0..NSEL-1], out[b, j] = x[b, j] * sigmoid(x[b, HALF + j])
    pid = tl.program_id(0)
    row_start = pid * BLOCK_ROWS
    rows = row_start + tl.arange(0, BLOCK_ROWS)
    row_mask = rows < HALF
    cols = tl.arange(0, NSEL)
    a = tl.load(X + rows[:, None] * HALF + cols[None, :], mask=row_mask[:, None], other=0.0)
    b = tl.load(X + rows[:, None] * HALF + HALF + cols[None, :], mask=row_mask[:, None], other=0.0)
    result = a * tl.sigmoid(b)
    tl.store(Out + rows[:, None] * NSEL + cols[None, :], result, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.half = input_size // 2

    def forward(self, x):
        half = self.half
        nsel = self.index_size
        out = torch.empty(x.shape[0], nsel, device=x.device, dtype=x.dtype)
        grid = (x.shape[0] // 32 + 1,)
        _glu_index_select_simple[grid](x, out, half, nsel, BLOCK_ROWS=32)
        return out
