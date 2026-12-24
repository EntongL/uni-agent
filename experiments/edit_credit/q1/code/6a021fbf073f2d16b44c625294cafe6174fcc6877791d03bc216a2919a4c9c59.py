import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, rows, cols, diagonal,
                           BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_ROWS
    col_start = tl.program_id(1) * BLOCK_COLS
    rows_off = row_start + tl.arange(0, BLOCK_ROWS)
    cols_off = col_start + tl.arange(0, BLOCK_COLS)
    row_mask = rows_off < rows
    col_mask = cols_off < cols
    mask = row_mask[:, None] & col_mask[None, :]
    # triu with diagonal: keep where col - row >= diagonal
    triu_mask = (cols_off[None, :] - rows_off[:, None]) >= diagonal
    keep = mask & triu_mask
    vals = tl.load(x_ptr + rows_off[:, None] * cols + cols_off[None, :],
                   mask=mask, other=0)
    result = tl.where(keep, vals, 0)
    # remainder with 3 (torch.remainder: result has sign of divisor for positive div)
    # torch.remainder(x, 3) = x - 3 * floor(x / 3)
    result = result - 3 * tl.floor(result / 3)
    tl.store(out_ptr + rows_off[:, None] * cols + cols_off[None, :],
             result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty_like(x)
        BLOCK_ROWS = 32
        BLOCK_COLS = 64
        grid = ((rows + BLOCK_ROWS - 1) // BLOCK_ROWS,
                (cols + BLOCK_COLS - 1) // BLOCK_COLS)
        _triu_remainder_kernel[grid](
            x, out, rows, cols, self.diagonal,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )
        return out
