import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_softmax_kernel(x_ptr, out_ptr, rows, cols, ROWS_PER_PROG: tl.constexpr):
    pid = tl.program_id(0)
    rows_per_row = tl.num_programs(0)
    # iterate over row blocks
    row_start = pid * ROWS_PER_PROG
    for r in range(row_start, row_start + ROWS_PER_PROG):
        row_idx = r // ROWS_PER_PROG + pid * 0  # actual row
        # compute row index properly
    # Simpler: each program handles a contiguous block of rows
    # row index for this program's block
    base_row = pid * ROWS_PER_PROG
    for i in tl.range(ROWS_PER_PROG):
        row = base_row + i
        if row < rows:
            cols_off = tl.arange(0, COLS_BLOCK)
            mask = cols_off < cols
            vals = tl.load(x_ptr + row * cols + cols_off, mask=mask, other=float('-inf'))
            v_max = tl.max(vals, axis=0)
            exp_vals = tl.exp(vals - v_max)
            denom = tl.sum(exp_vals, axis=0)
            result = exp_vals / denom
            tl.store(out_ptr + row * cols + cols_off, result, mask=mask)


@triton.jit
def _clone_softmax_kernel_v2(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    cols_off = tl.arange(0, BLOCK_SIZE)
    mask = cols_off < cols
    vals = tl.load(x_ptr + row * cols + cols_off, mask=mask, other=float('-inf'))
    v_max = tl.max(vals, axis=0)
    exp_vals = tl.exp(vals - v_max)
    denom = tl.sum(exp_vals, axis=0)
    result = exp_vals / denom
    tl.store(out_ptr + row * cols + cols_off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK_SIZE = triton.next_power_of_2(cols)
        grid = (rows,)
        _clone_softmax_kernel_v2[grid](x, out, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
