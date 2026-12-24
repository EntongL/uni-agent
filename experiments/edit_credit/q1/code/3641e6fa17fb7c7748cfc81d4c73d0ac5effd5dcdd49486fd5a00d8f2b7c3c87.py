import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def min_sigmoid_kernel(
    x_ptr, out_ptr, num_rows, num_cols, BLOCK_COLS: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_COLS)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=float('inf'))
    row_min = tl.min(x)
    result = tl.sigmoid(row_min)
    tl.store(out_ptr + row, result)


@triton.jit
def min_sigmoid_kernel_loop(
    x_ptr, out_ptr, num_rows, num_cols, BLOCK_COLS: tl.constexpr
):
    # Fixed grid of 256 programs, loop with tl.num_programs(0)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for row in range(pid, num_rows, num_progs):
        cols = tl.arange(0, BLOCK_COLS)
        mask = cols < num_cols
        x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=float('inf'))
        row_min = tl.min(x)
        result = tl.sigmoid(row_min)
        tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        num_rows, num_cols = x.shape
        out = torch.empty(num_rows, dtype=x.dtype, device=x.device)
        BLOCK_COLS = triton.next_power_of_2(num_cols)
        min_sigmoid_kernel_loop[(256,)](x, out, num_rows, num_cols, BLOCK_COLS=BLOCK_COLS)
        return out
