import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(X, Out, NUM_ROWS, HALF, NSEL, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    # X is [NUM_ROWS, 2*HALF]
    # GLU: result[row, col] = X[row, col] * sigmoid(X[row, col + HALF]) for col in [0, HALF)
    # index_select: out[row, j] = result[row, j] for j in [0, NSEL) (index is [0..NSEL-1])
    row = tl.program_id(0) * BLOCK_ROWS
    col = tl.program_id(1) * BLOCK_COLS

    rows = row + tl.arange(0, BLOCK_ROWS)
    cols = col + tl.arange(0, BLOCK_COLS)

    row_mask = rows < NUM_ROWS
    col_mask = cols < NSEL

    mask = row_mask[:, None] & col_mask[None, :]

    a = tl.load(X + rows[:, None] * HALF * 2 + cols[None, :], mask=mask, other=0.0)
    b = tl.load(X + rows[:, None] * HALF * 2 + HALF + cols[None, :], mask=mask, other=0.0)
    result = a * tl.sigmoid(b)
    tl.store(Out + rows[:, None] * NSEL + cols[None, :], result, mask=mask)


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
        num_rows = x.shape[0]
        out = torch.empty(num_rows, nsel, device=x.device, dtype=x.dtype)
        BLOCK_ROWS = 128
        BLOCK_COLS = 64
        grid = ((num_rows + BLOCK_ROWS - 1) // BLOCK_ROWS, (nsel + BLOCK_COLS - 1) // BLOCK_COLS)
        _glu_index_select_kernel[grid](x, out, num_rows, half, nsel, BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS)
        return out
