import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_kernel(x_ptr, out_ptr, height, width, diagonal,
                 BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    rows_per_block = BLOCK_H
    num_row_blocks = tl.cdiv(height, BLOCK_H)
    row_start = (pid // num_row_blocks) * rows_per_block
    col_start = (pid % num_row_blocks) * BLOCK_W

    row_off = row_start + tl.arange(0, BLOCK_H)
    col_off = col_start + tl.arange(0, BLOCK_W)

    row_mask = row_off < height
    col_mask = col_off < width
    mask = row_mask[:, None] & col_mask[None, :]

    # triu with diagonal: keep element if col - row >= diagonal
    keep = (col_off[None, :] - row_off[:, None]) >= diagonal

    vals = tl.load(x_ptr + row_off[:, None] * width + col_off[None, :],
                   mask=mask, other=0.0)
    result = tl.where(mask & keep, vals, 0.0)
    tl.store(out_ptr + row_off[:, None] * width + col_off[None, :],
             result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clone_shape, triu_diagonal):
        super().__init__()
        self.triu_diagonal = triu_diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        BLOCK_H = 32
        BLOCK_W = 32
        num_row_blocks = (height + BLOCK_H - 1) // BLOCK_H
        grid = (batch * num_row_blocks * ((width + BLOCK_W - 1) // BLOCK_W),)
        _triu_kernel[grid](
            x, out, height, width, self.triu_diagonal,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
