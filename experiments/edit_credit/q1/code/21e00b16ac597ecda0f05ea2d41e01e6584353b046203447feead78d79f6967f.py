import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, row_stride, col_stride, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x_ptr = X + row * row_stride + offs * col_stride
    x = tl.load(x_ptr, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_shift = tl.where(mask, x - x_max, float('-inf'))
    exp = tl.exp(x_shift)
    exp_sum = tl.sum(exp, axis=0)
    y = exp / exp_sum
    y_ptr = Y + row * row_stride + offs * col_stride
    tl.store(y_ptr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        dim = self.input_shape
        ndim = x.dim()
        N = x.shape[dim]

        # General strided layout: rows = all elements except the softmax dim.
        # Each program reads a contiguous (in memory) run of N values along `dim`.
        row_stride = x.stride(dim)
        col_stride = x.stride(dim)
        rows = x.numel() // N

        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_kernel[(rows,)](x, out, row_stride, col_stride, N, BLOCK_SIZE=BLOCK_SIZE)

        return out
