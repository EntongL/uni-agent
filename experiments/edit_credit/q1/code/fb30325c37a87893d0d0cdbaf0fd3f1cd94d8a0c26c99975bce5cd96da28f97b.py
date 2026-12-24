import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_rows_kernel(
    x_ptr, out_ptr,
    rows, cols,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    x = tl.load(x_ptr + row * cols + tl.arange(0, BLOCK_COLS))
    x_max = tl.max(x)
    e = tl.exp(x - x_max)
    out = e / tl.sum(e)
    tl.store(out_ptr + row * cols + tl.arange(0, BLOCK_COLS), out)


@triton.jit
def _softmax_cols_kernel(
    x_ptr, out_ptr,
    rows, cols,
    BLOCK_ROWS: tl.constexpr,
):
    col = tl.program_id(0)
    x = tl.load(x_ptr + tl.arange(0, BLOCK_ROWS) * cols + col)
    x_max = tl.max(x)
    e = tl.exp(x - x_max)
    out = e / tl.sum(e)
    tl.store(out_ptr + tl.arange(0, BLOCK_ROWS) * cols + col, out)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty((rows, cols), device=x.device, dtype=x.dtype)
        if self.dim == 0:
            _softmax_cols_kernel[(cols,)](
                x, out, rows, cols,
                BLOCK_ROWS=triton.next_power_of_2(rows),
            )
        else:
            _softmax_rows_kernel[(rows,)](
                x, out, rows, cols,
                BLOCK_COLS=triton.next_power_of_2(cols),
            )
        return out
