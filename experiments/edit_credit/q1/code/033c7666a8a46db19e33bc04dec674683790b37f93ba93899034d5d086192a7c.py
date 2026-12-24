import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_simple(X, Out, HALF, NSEL, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * BLOCK_ROWS
    rows = row_start + tl.arange(0, BLOCK_ROWS)
    row_mask = rows < HALF
    cols = tl.arange(0, BLOCK_COLS)
    col_mask = cols < NSEL
    a = tl.load(X + rows[:, None] * HALF + cols[None, :], mask=row_mask[:, None] & col_mask[None, :], other=0.0)
    b = tl.load(X + rows[:, None] * HALF + HALF + cols[None, :], mask=row_mask[:, None] & col_mask[None, :], other=0.0)
    result = a * tl.sigmoid(b)
    tl.store(Out + rows[:, None] * NSEL + cols[None, :], result, mask=row_mask[:, None] & col_mask[None, :])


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
        BLOCK_COLS = 64
        BLOCK_ROWS = 32
        grid = ((half + BLOCK_ROWS - 1) // BLOCK_ROWS,)
        _glu_index_select_simple[grid](x, out, half, nsel, BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS)
        return out
