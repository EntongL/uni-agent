import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(X, Out, M, N, exponent,
                         BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * N + tl.arange(0, BLOCK_N))
    y = tl.math.exp2(x * exponent * 1.4426950408889634)
    total = tl.sum(y, axis=0)
    out = y / total
    tl.store(Out + row * N + tl.arange(0, BLOCK_N), out)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        grid = (M,)
        _pow_softmax_kernel[grid](
            x, out, M, N, self.exponent,
            BLOCK_N=N,
        )
        return out
