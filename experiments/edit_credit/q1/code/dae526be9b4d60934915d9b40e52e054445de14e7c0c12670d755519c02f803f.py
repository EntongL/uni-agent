import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(
    x_ptr, out_ptr, rows, cols, clamp_val,
    ROWS_PER_PROG: tl.constexpr,
    COLS_BLOCK: tl.constexpr,
):
    row0 = tl.program_id(0) * ROWS_PER_PROG
    # load a block of rows [row0, row0+ROWS_PER_PROG) x [0, cols)
    row_idx = row0 + tl.arange(0, ROWS_PER_PROG)
    row_mask = row_idx < rows
    # load columns in chunks to keep register usage bounded
    x = tl.zeros((ROWS_PER_PROG, COLS_BLOCK), dtype=tl.float32)
    for c in range(0, cols, COLS_BLOCK):
        col_idx = c + tl.arange(0, COLS_BLOCK)
        col_mask = col_idx < cols
        mask = row_mask[:, None] & col_mask[None, :]
        tile = tl.load(x_ptr + row_idx[:, None] * cols + col_idx[None, :],
                       mask=mask, other=0.0)
        tile = tl.minimum(tl.maximum(tile, -clamp_val), clamp_val)
        x = tl.where(col_mask[None, :], tile, x)
    # softmax along columns
    row_max = tl.max(x, axis=1)
    exp = tl.exp(x - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    result = exp / denom[:, None]
    for c in range(0, cols, COLS_BLOCK):
        col_idx = c + tl.arange(0, COLS_BLOCK)
        col_mask = col_idx < cols
        mask = row_mask[:, None] & col_mask[None, :]
        tl.store(out_ptr + row_idx[:, None] * cols + col_idx[None, :],
                 result, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape[0], x.shape[1]
        rows_pow2 = _next_pow2(rows)
        cols_pow2 = _next_pow2(cols)
        ROWS_PER_PROG = min(rows_pow2, 16)
        COLS_BLOCK = cols_pow2
        grid = (rows // ROWS_PER_PROG + 1, 1)
        _clamp_softmax_kernel[grid](
            x, out, rows, cols, self.clamp_val,
            ROWS_PER_PROG=ROWS_PER_PROG,
            COLS_BLOCK=COLS_BLOCK,
            num_warps=4,
        )
        return out
