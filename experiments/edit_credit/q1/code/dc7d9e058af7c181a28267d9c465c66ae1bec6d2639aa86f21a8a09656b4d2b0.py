import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softplus_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    ybase = Y + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)
    cs = tl.cumsum(x, 0)
    # softplus stable: log(1+exp(x))
    sp = tl.where(cs > 20.0, cs, tl.log(1.0 + tl.exp(cs)))
    tl.store(ybase + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        y = torch.empty_like(x)
        _cumsum_softplus_kernel[(M,)](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
