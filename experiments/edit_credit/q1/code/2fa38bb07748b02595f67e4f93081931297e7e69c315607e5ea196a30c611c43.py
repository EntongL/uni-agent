import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_kernel(X, Bias, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    result = m + tl.log(s)
    bias = tl.load(Bias)
    tl.store(Out + row, result + bias)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        bias = torch.stack([p for p in self.paramlist]).sum()
        n = x.shape[1]
        BLOCK_N = triton.next_power_of_2(n)
        _logsumexp_kernel[(x.shape[0],)](x, bias, out, n, BLOCK_N=BLOCK_N)
        return out
