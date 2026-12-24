import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(
    x_ptr, out_ptr,
    x_rows, x_cols, out_rows, out_cols,
    dim,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)

    row_off = row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col_off = col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)

    row_mask = row_off < x_rows
    col_mask = col_off < x_cols

    x = tl.load(x_ptr + row_off[:, None] * x_cols + col_off[None, :],
                mask=row_mask[:, None] & col_mask[None, :],
                other=float('-inf'))

    x_max = tl.max(x, axis=1)
    x_exp = tl.exp(x - x_max[:, None])
    x_sum = tl.sum(x_exp, axis=1)
    y = x_exp / x_sum[:, None]

    # write into out at [row, dim, col] where out shape = [x_rows, 1, x_cols]
    # out layout: out_rows = x_rows, out_cols = x_cols, dim=1 (unsqueeze axis)
    # out index = row * out_cols + col  (since the inserted axis has size 1)
    tl.store(out_ptr + row_off[:, None] * out_cols + col_off[None, :],
             y,
             mask=row_mask[:, None] & col_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape[:self.dim] + (1,) + x.shape[self.dim + 1:],
                          device=x.device, dtype=x.dtype)
        x_rows, x_cols = x.shape
        out_rows, out_cols = out.shape
        grid = (1, 1)
        _softmax_unsqueeze_kernel[grid](
            x, out, x_rows, x_cols, out_rows, out_cols, self.dim,
            BLOCK_ROWS=x_rows, BLOCK_COLS=x_cols,
        )
        return out
