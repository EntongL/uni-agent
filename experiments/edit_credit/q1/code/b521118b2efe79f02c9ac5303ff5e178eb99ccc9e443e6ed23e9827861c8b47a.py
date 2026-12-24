import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, rows, cols, diagonal,
                           BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    row_block = tl.program_id(0)
    col_block = tl.program_id(1)

    row_start = row_block * BLOCK_ROWS
    col_start = col_block * BLOCK_COLS

    rows_idx = row_start + tl.arange(0, BLOCK_ROWS)
    cols_idx = col_start + tl.arange(0, BLOCK_COLS)

    row_mask = rows_idx < rows
    col_mask = cols_idx < cols

    # load tile
    offsets = rows_idx[:, None] * cols + cols_idx[None, :]
    mask = row_mask[:, None] & col_mask[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    # triu: keep where col - row >= diagonal
    triu_mask = (cols_idx[None, :] - rows_idx[:, None]) >= diagonal
    result = tl.where(triu_mask & mask, x, 0.0)

    # torch.remainder(x, 3) = x - 3 * floor(x / 3)
    result = result - 3.0 * tl.math.floor(result / 3.0)

    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty_like(x)
        BLOCK_ROWS = 16
        BLOCK_COLS = 64
        grid_0 = (rows + BLOCK_ROWS - 1) // BLOCK_ROWS
        grid_1 = (cols + BLOCK_COLS - 1) // BLOCK_COLS
        _triu_remainder_kernel[(grid_0, grid_1)](
            x, out, rows, cols, self.diagonal,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )
        return out
