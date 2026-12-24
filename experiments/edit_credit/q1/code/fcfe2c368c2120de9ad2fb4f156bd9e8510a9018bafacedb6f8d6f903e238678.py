import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    x_ptr, out_ptr,
    num_cols_out,
    num_cols_in,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS_OUT: tl.constexpr,
):
    # Each program handles a tile of rows x cols_out
    row_start = tl.program_id(0) * BLOCK_ROWS
    col_start = tl.program_id(1) * BLOCK_COLS_OUT

    row_mask = row_start + tl.arange(0, BLOCK_ROWS)
    col_mask = col_start + tl.arange(0, BLOCK_COLS_OUT)

    # Load x[row_start:row_start+BLOCK_ROWS, col_start:col_start+BLOCK_COLS_OUT]
    # This is the first half (gate input)
    a_ptr = x_ptr + (row_start + tl.arange(0, BLOCK_ROWS))[:, None] * num_cols_in
    a = tl.load(a_ptr + (col_start + tl.arange(0, BLOCK_COLS_OUT))[None, :])

    # Load x[row_start:row_start+BLOCK_ROWS, col_start + num_cols_out : col_start + num_cols_out + BLOCK_COLS_OUT]
    # This is the second half (sigmoid gate)
    b = tl.load(a_ptr + (col_start + num_cols_out + tl.arange(0, BLOCK_COLS_OUT))[None, :])

    result = a * tl.sigmoid(b)

    out_ptr + (row_start + tl.arange(0, BLOCK_ROWS))[:, None] * num_cols_out
    tl.store(
        out_ptr + (row_start + tl.arange(0, BLOCK_ROWS))[:, None] * num_cols_out
                + (col_start + tl.arange(0, BLOCK_COLS_OUT))[None, :],
        result,
    )


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.index_size = index_size
        self.num_cols_in = input_size // 2  # after GLU split

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty(batch, self.index_size, device=x.device, dtype=x.dtype)
        BLOCK_ROWS = 64
        BLOCK_COLS_OUT = 64
        grid = ((batch + BLOCK_ROWS - 1) // BLOCK_ROWS, (self.index_size + BLOCK_COLS_OUT - 1) // BLOCK_COLS_OUT)
        _glu_index_select_kernel[grid](x, out, self.index_size, self.num_cols_in,
                                       BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS_OUT=BLOCK_COLS_OUT)
        return out
