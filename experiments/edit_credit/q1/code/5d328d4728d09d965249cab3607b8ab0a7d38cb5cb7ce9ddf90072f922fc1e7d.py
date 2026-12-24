import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus(x):
    # stable softplus: log(1 + exp(x))
    return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))


@triton.jit
def _cumsum_softplus_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    base = X + row * N
    x = tl.load(base + offs_n, mask=mask)
    c = tl.cumsum(x, 0)
    c = _softplus(c)
    obase = OUT + row * N
    tl.store(obase + offs_n, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_softplus_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
