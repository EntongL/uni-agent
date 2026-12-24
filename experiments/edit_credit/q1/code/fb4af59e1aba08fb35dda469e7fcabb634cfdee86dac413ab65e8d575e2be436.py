import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_bias_kernel(X, Out, B0, B1, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    result = m + tl.log(s) + B0 + B1
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        n = x.shape[1]
        p0 = self.paramlist[0].item()
        p1 = self.paramlist[1].item()
        _logsumexp_bias_kernel[(x.shape[0],)](x, out, p0, p1, n, BLOCK=128)
        return out
