import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    ybase = Y + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(ybase + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        dim = self.input_shape
        ndim = x.dim()
        N = x.shape[dim]
        outer = 1
        for i in range(ndim):
            if i != dim:
                outer *= x.shape[i]

        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_kernel[(outer,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
