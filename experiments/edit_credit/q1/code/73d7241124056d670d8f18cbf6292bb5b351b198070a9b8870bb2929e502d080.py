import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, rows, cols, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_COLS)
    mask = col_offsets < cols
    x = tl.load(x_ptr + row * cols + col_offsets, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    exp_sum = tl.sum(exp_x, axis=0)
    result = exp_x / exp_sum
    tl.store(out_ptr + row * cols + col_offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK_COLS = 128
        _softmax_kernel[(rows,)](x, out, rows, cols, BLOCK_COLS=BLOCK_COLS)
        return out
