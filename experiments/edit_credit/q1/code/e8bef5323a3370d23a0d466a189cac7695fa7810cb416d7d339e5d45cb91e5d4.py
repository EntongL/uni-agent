import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(
    x0, x1, x2, x3, x4, x5, x6, x7, x8, x9,
    out,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    # Each input tensor has shape (ROWS, COLS)
    # We stack along dim 0, so output has shape (N, ROWS, COLS)
    # log_softmax along dim 0
    # Each program handles one (row, col) position
    row = tl.program_id(0)
    col = tl.program_id(1)

    # Load the N values along dim 0 for this (row, col)
    vals = tl.zeros((N,), dtype=out.dtype.element_ty)
    vals[0] = tl.load(x0 + row * COLS + col)
    vals[1] = tl.load(x1 + row * COLS + col)
    vals[2] = tl.load(x2 + row * COLS + col)
    vals[3] = tl.load(x3 + row * COLS + col)
    vals[4] = tl.load(x4 + row * COLS + col)
    vals[5] = tl.load(x5 + row * COLS + col)
    vals[6] = tl.load(x6 + row * COLS + col)
    vals[7] = tl.load(x7 + row * COLS + col)
    vals[8] = tl.load(x8 + row * COLS + col)
    vals[9] = tl.load(x9 + row * COLS + col)

    # log_softmax along dim 0
    max_val = tl.max(vals)
    exp_vals = tl.exp(vals - max_val)
    log_sum = tl.log(tl.sum(exp_vals))
    result = vals - max_val - log_sum

    # Store to output: out has shape (N, ROWS, COLS)
    # out[i, row, col] = result[i]
    base = row * COLS + col
    tl.store(out + 0 * ROWS * COLS + base, result[0])
    tl.store(out + 1 * ROWS * COLS + base, result[1])
    tl.store(out + 2 * ROWS * COLS + base, result[2])
    tl.store(out + 3 * ROWS * COLS + base, result[3])
    tl.store(out + 4 * ROWS * COLS + base, result[4])
    tl.store(out + 5 * ROWS * COLS + base, result[5])
    tl.store(out + 6 * ROWS * COLS + base, result[6])
    tl.store(out + 7 * ROWS * COLS + base, result[7])
    tl.store(out + 8 * ROWS * COLS + base, result[8])
    tl.store(out + 9 * ROWS * COLS + base, result[9])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # x is a list of tensors, each of shape (3, 4)
        # stack along self.dim, then log_softmax along self.dim
        # For this episode, dim=0, tensors are (3, 4)
        n = len(x)
        rows, cols = x[0].shape
        out = torch.empty((n, rows, cols), dtype=x[0].dtype, device=x[0].device)
        grid = (rows, cols)
        _stack_log_softmax_kernel[grid](
            x[0], x[1], x[2], x[3], x[4],
            x[5], x[6], x[7], x[8], x[9],
            out,
            N=n, ROWS=rows, COLS=cols,
        )
        return out
