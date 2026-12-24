import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, rows, cols, diagonal,
                           BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    pid = tl.program_id(0)
    num_col_blocks = tl.cdiv(cols, BLOCK_COLS)
    row_block = pid // num_col_blocks
    col_block = pid % num_col_blocks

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

    # remainder mod 3
    result = tl.math.fmod(result, 3.0)
    # torch.remainder has sign of divisor (positive), fmod has sign of dividend
    # for positive divisor 3: remainder = fmod + 3 * floor(x/3) adjustment
    # Actually torch.remainder(x, 3) = x - 3 * floor(x / 3)
    # fmod(x, 3) = x - 3 * trunc(x / 3)
    # They differ when x is negative: remainder gives [0, 3), fmod gives (-3, 3)
    # Fix: add 3 where result < 0
    result = tl.where(result < 0, result + 3, result)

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
        grid = (tl.cdiv(rows, BLOCK_ROWS) * tl.cdiv(cols, BLOCK_COLS),)
        _triu_remainder_kernel[(grid,)](
            x, out, rows, cols, self.diagonal,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )
        return out
