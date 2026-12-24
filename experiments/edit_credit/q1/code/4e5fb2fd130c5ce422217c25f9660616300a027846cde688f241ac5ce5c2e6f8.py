import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, R, C, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)

    base = X + r * C
    ybase = Y + r * C
    offs = c * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < C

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
        R = 1
        C = 1
        for i in range(x.dim()):
            if i < dim:
                R *= x.shape[i]
            elif i > dim:
                C *= x.shape[i]
            else:
                C *= x.shape[i]
        x = x.view(R, C)
        y = y.view(R, C)

        BLOCK_SIZE = triton.next_power_of_2(C)
        _softmax_kernel[(R, C // BLOCK_SIZE)](x, y, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(x.shape)
