import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_square_kernel(x_ptr, out_ptr,
                               num_rows, num_cols):
    row = tl.program_id(0)
    row_base = x_ptr + row * num_cols
    offs = tl.arange(0, num_cols)

    x = tl.load(row_base + offs)
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    sum_exp = tl.sum(exp_x, axis=0)
    log_softmax = (x - x_max) - tl.log(sum_exp)
    out = tl.square(log_softmax)
    tl.store(out_ptr + row * num_cols + offs, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        num_rows, num_cols = x.shape
        out = torch.empty_like(x)
        _log_softmax_square_kernel[(num_rows,)](x, out, num_rows, num_cols)
        return out
