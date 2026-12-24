import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_bias_kernel(X, Bias, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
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
        bias = torch.stack([p.reshape(()) for p in self.paramlist]).sum().reshape(1)
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        n = x.shape[1]
        _logsumexp_bias_kernel[(x.shape[0],)](x, bias, out, n, BLOCK=128)
        return out
