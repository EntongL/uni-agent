import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, stride_row, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * stride_row
    ybase = Y + row * stride_row

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    out = e / s
    tl.store(ybase + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.shape[self.input_shape]
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_kernel[(x.shape[0],)](
            x, y, x.stride(0), N, BLOCK_SIZE=BLOCK_SIZE
        )
        return y
