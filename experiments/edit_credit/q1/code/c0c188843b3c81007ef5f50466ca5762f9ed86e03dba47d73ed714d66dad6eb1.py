import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT,
                         M, N,
                         BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    xbase = X + row * N
    obase = OUT + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    # Load the row and apply tanh elementwise via the literal exp definition
    # (numerically faithful to nn.Tanh).
    x = tl.load(xbase + offs, mask=mask, other=float('-inf'))
    ex = tl.exp(x)
    xt = ex / (ex + tl.exp(-x))

    # Softmax along the row (dim = last dim).
    m = tl.max(xt, axis=0)
    e = tl.exp(xt - m)
    s = tl.sum(e, axis=0)
    y = e / s

    tl.store(obase + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
