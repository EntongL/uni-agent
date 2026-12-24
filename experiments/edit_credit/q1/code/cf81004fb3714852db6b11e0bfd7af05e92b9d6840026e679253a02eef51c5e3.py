import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, dim, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * n_cols + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_shift = x - x_max
    x_exp = tl.exp(x_shift)
    x_sum = tl.sum(x_exp, axis=0)
    result = x_exp / x_sum
    tl.store(out_ptr + row * n_cols + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        dim = self.input_shape
        rows = x.shape[0]
        cols = x.shape[1]
        BLOCK = triton.next_power_of_2(cols)
        grid = (rows,)
        _softmax_kernel[grid](x, out, dim, cols, BLOCK=BLOCK)
        return out
