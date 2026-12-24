import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, C, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # row-major: base offset of this softmax row (skip the softmax axis C)
    base = (row // C) * C + (row % C)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(Y + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        dim = self.input_shape
        C = x.shape[dim]
        outer = x.numel() // C
        BLOCK_SIZE = triton.next_power_of_2(C)
        _softmax_kernel[(outer,)](x, y, C, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
        return y
