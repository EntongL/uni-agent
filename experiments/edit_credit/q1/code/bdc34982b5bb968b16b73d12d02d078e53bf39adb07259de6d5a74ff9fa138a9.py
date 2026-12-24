import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(X, Out, dim, exponent, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(X + row * N + cols)
    v = tl.exp2(x * exponent * 1.4426950408889634)
    total = tl.sum(v, axis=0)
    y = v / total
    tl.store(Out + row * N + cols, y)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.dim]
        rows = x.shape[0]
        _pow_softmax_kernel[(rows,)](
            x, out, self.dim, self.exponent, N=N
        )
        return out
