import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_sum = tl.sum(tl.exp(x - x_max), axis=0)
    result = x_max + tl.log(exp_sum)
    tl.store(Out + row, result)


@triton.jit
def _add_scalar_kernel(X, Out, S, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask)
    tl.store(Out + row * N + offs, x + S, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty_like(x)
        _logsumexp_kernel[(rows,)](x, out, cols, BLOCK_N=triton.next_power_of_2(cols))
        scalar = 0.0
        for p in self.paramlist:
            scalar = scalar + p.item()
        _add_scalar_kernel[(rows,)](out, out, scalar, cols, BLOCK_N=triton.next_power_of_2(cols))
        return out
