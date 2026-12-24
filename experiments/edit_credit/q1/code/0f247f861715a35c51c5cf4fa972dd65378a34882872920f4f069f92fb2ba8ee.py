import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(X, Y, n, n_cols, BLOCK_SIZE: tl.constexpr):
    # Softmax along the last (contiguous) dimension; one program per row.
    row = tl.program_id(0)
    base = row.to(tl.int64) * n_cols

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n

    x = tl.load(X + base + col_offsets, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    y = exp_x / denom
    tl.store(Y + base + col_offsets, y, mask=mask)


@triton.jit
def _softmax_col_kernel(X, Y, n, n_cols, BLOCK_SIZE: tl.constexpr):
    # Softmax along dim 0 (column-wise); one program per column.
    col = tl.program_id(0)
    row_offsets = tl.arange(0, BLOCK_SIZE)
    mask = row_offsets < n

    ptr = X + row_offsets.to(tl.int64) * n_cols + col
    x = tl.load(ptr, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    y = exp_x / denom
    tl.store(Y + row_offsets.to(tl.int64) * n_cols + col, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.dim = input_shape
        self._plan = None

    def _make_plan(self, shape):
        n_rows, n_cols = shape
        if self.dim == 0:
            block = triton.next_power_of_2(n_rows)
            plan = (_softmax_col_kernel, (n_cols,), n_rows, n_cols, block)
        else:
            block = triton.next_power_of_2(n_cols)
            plan = (_softmax_row_kernel, (n_rows,), n_cols, n_cols, block)
        self._plan = plan
        return plan

    def forward(self, x):
        if self._plan is None:
            self._make_plan(tuple(x.shape))
        kern, grid, n, n_cols, block = self._plan
        out = torch.empty_like(x)
        kern[grid](x, out, n, n_cols, BLOCK_SIZE=block)
        return out
