import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(X, Out, N, exponent, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    v = tl.exp2(x * exponent * 1.4426950408889634)
    out = v / tl.sum(v, axis=0)
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.dim]
        grid = (x.numel() // N,)
        _pow_softmax_kernel[grid](x, out, N, self.exponent, BLOCK_N=N)
        return out
