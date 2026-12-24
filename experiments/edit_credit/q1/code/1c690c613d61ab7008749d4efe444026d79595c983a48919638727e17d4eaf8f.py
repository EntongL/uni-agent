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

    if dim == 0:
        x_max = tl.max(x, axis=0)
        x_exp = tl.exp(x - x_max[None, :])
        x_sum = tl.sum(x_exp, axis=0)
        y = x_exp / x_sum[None, :]
    else:
        x_max = tl.max(x, axis=1)
        x_exp = tl.exp(x - x_max[:, None])
        x_sum = tl.sum(x_exp, axis=1)
        y = x_exp / x_sum[:, None]

    if dim == 0:
        # out shape: [1, x_rows, x_cols]
        # flat index: row * out_cols + col  (out_rows=1, so leading dim contributes 0)
        tl.store(out_ptr + row_off[:, None] * out_cols + col_off[None, :],
                 y,
                 mask=row_mask[:, None] & col_mask[None, :])
    else:
        # out shape: [x_rows, 1, x_cols]
        # flat index: row * out_cols + col
        tl.store(out_ptr + row_off[:, None] * out_cols + col_off[None, :],
                 y,
                 mask=row_mask[:, None] & col_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out_shape = list(x.shape)
        out_shape.insert(self.dim, 1)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        x_rows, x_cols = x.shape
        out_rows = out_shape[0] if len(out_shape) > 0 else 1
        out_cols = out_shape[-1]
        grid = (1, 1)
        _softmax_unsqueeze_kernel[grid](
            x, out, x_rows, x_cols, out_rows, out_cols, self.dim,
            BLOCK_ROWS=x_rows, BLOCK_COLS=x_cols,
        )
        return out
