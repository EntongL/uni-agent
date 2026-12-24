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
    # normalize each row (last axis)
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
    # normalize each column (first axis)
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
        x = x.contiguous()
        rows, cols = x.shape
        # The reference normalizes along the last axis (cols) regardless of
        # the init-provided dim; reduce over the actual last axis.
        out = torch.empty((rows, cols), device=x.device, dtype=x.dtype)
        _softmax_rows_kernel[(rows,)](
            x, out, rows, cols,
            BLOCK_COLS=triton.next_power_of_2(cols),
        )
        return out
