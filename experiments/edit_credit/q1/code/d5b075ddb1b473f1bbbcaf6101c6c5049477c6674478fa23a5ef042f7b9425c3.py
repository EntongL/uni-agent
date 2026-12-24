import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(X, Y, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * n_cols

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    x = tl.load(X + base + col_offsets, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    y = exp_x / denom
    tl.store(Y + base + col_offsets, y, mask=mask)


@triton.jit
def _softmax_col_kernel(X, Y, n_rows, BLOCK_SIZE: tl.constexpr):
    col = tl.program_id(0)
    row_offsets = tl.arange(0, BLOCK_SIZE)
    mask = row_offsets < n_rows

    x = tl.load(X + row_offsets.to(tl.int64) * n_rows + col, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    y = exp_x / denom
    tl.store(Y + row_offsets.to(tl.int64) * n_rows + col, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.dim = input_shape

    def forward(self, x):
        if self.dim == 0:
            out = torch.empty_like(x)
            n_rows = x.shape[0]
            BLOCK_SIZE = triton.next_power_of_2(n_rows)
            _softmax_col_kernel[(x.shape[1],)](x, out, n_rows, BLOCK_SIZE=BLOCK_SIZE)
            return out

        out = torch.empty_like(x)
        n_cols = x.shape[1]
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _softmax_row_kernel[(x.shape[0],)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
