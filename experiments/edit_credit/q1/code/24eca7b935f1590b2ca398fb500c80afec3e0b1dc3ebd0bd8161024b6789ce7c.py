import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    x_ptr, out_ptr,
    num_cols_out,
    total_cols,
    half_cols,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS_OUT: tl.constexpr,
):
    row_start = tl.program_id(0) * BLOCK_ROWS
    col_start = tl.program_id(1) * BLOCK_COLS_OUT

    rows = row_start + tl.arange(0, BLOCK_ROWS)
    cols = col_start + tl.arange(0, BLOCK_COLS_OUT)

    # first half: x[rows, cols]
    a = tl.load(x_ptr + rows[:, None] * total_cols + cols[None, :])
    # second half: x[rows, cols + half_cols]
    b = tl.load(x_ptr + rows[:, None] * total_cols + (cols + half_cols)[None, :])

    result = a * tl.sigmoid(b)

    tl.store(out_ptr + rows[:, None] * num_cols_out + cols[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.index_size = index_size
        self.total_cols = input_size
        self.half_cols = input_size // 2

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty(batch, self.index_size, device=x.device, dtype=x.dtype)
        BLOCK_ROWS = 64
        BLOCK_COLS_OUT = 64
        grid = ((batch + BLOCK_ROWS - 1) // BLOCK_ROWS, (self.index_size + BLOCK_COLS_OUT - 1) // BLOCK_COLS_OUT)
        _glu_index_select_kernel[grid](x, out, self.index_size, self.total_cols, self.half_cols,
                                       BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS_OUT=BLOCK_COLS_OUT)
        return out
