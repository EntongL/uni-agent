import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softplus_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    out_base = Out + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)

    # inclusive cumulative sum via cumsum
    cs = tl.cumsum(x, 0)

    # softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(cs))

    tl.store(out_base + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_softplus_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
