import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_kernel(X, P0, P1, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    result = m + tl.log(s)
    p0 = tl.load(P0)
    p1 = tl.load(P1)
    tl.store(Out + row, result + p0 + p1)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        n_rows, n_cols = x.shape
        out = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(n_cols)
        _logsumexp_kernel[(n_rows,)](x, self.paramlist[0], self.paramlist[1], out, n_cols, BLOCK_N=BLOCK_N)
        return out
