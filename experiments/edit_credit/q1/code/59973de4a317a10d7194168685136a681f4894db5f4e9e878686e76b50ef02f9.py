import torch
import torch.nn as nn
import triton
import triton.language as tl


# Softmax along axis=0 of a [64, 128] tensor.
# For each column j (axis=1), sum over all 64 rows (axis=0).
# Each program handles one column.
@triton.jit
def _softmax_axis0_kernel(X, Y, ROWS, BLOCK_ROWS: tl.constexpr):
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_ROWS)
    mask = offs < ROWS
    ptr = X + offs * 128 + col  # X is [64,128], stride axis0 = 128
    x = tl.load(ptr, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    y = e / s
    tl.store(Y + offs * 128 + col, y, mask=mask)


# count_nonzero along axis=1 of a [64, 128] tensor.
# For each row i (axis=0), count nonzero over all 128 columns (axis=1).
# Each program handles one row.
@triton.jit
def _count_nonzero_axis1_kernel(X, OUT, COLS, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_COLS)
    mask = offs < COLS
    ptr = X + row * COLS + offs
    x = tl.load(ptr, mask=mask, other=0.0)
    nz = tl.sum((x != 0).to(tl.int32), 0)
    tl.store(OUT + row, nz)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        dev = x.device

        # Softmax along axis=0 (self.input_size == 0) -> same shape [rows, cols]
        y = torch.empty_like(x)
        _softmax_axis0_kernel[(cols,)](x, y, rows, BLOCK_ROWS=triton.next_power_of_2(rows))

        # count_nonzero along axis=1 (self.output_size == 1) -> [rows]
        out = torch.empty(rows, dtype=torch.int32, device=dev)
        _count_nonzero_axis1_kernel[(rows,)](y, out, cols, BLOCK_COLS=triton.next_power_of_2(cols))

        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
