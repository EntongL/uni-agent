import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_add_kernel(X, Out, P0, P1, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_sum = tl.sum(tl.exp(x - x_max), axis=0)
    result = x_max + tl.log(exp_sum)
    scalar = tl.load(P0) + tl.load(P1)
    tl.store(Out + row, result + scalar)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty(rows, device=x.device, dtype=x.dtype)
        _logsumexp_add_kernel[(rows,)](
            x, out, self.paramlist[0], self.paramlist[1], cols,
            BLOCK_N=triton.next_power_of_2(cols),
        )
        return out
