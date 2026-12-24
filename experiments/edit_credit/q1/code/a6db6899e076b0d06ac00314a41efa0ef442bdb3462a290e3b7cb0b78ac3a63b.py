import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softplus_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * N
    vals = tl.load(base + offs, mask=mask)
    # cumsum along the feature axis within the block
    cs = tl.cumsum(vals, axis=0)
    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(cs))
    obase = Out + row * N
    tl.store(obase + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_softplus_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
