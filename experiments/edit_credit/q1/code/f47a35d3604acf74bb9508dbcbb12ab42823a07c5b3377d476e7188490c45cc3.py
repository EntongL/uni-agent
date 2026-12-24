import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Y, dim, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    w = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + (b * dim + offs) * dim + w)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    tl.store(Y + (b * dim + offs) * dim + w, tl.cos(p))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        batch, height, width = x.shape
        y = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(height)
        _softmax_cos_kernel[(batch, width)](x, y, height, BLOCK=BLOCK)
        return y
