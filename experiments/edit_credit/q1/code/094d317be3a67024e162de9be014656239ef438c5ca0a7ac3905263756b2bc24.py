import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softplus_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xptr = X + row * N + offs
    x = tl.load(xptr, mask=mask)
    # cumsum along the feature dimension (row-wise)
    cs = tl.cumsum(x, 0)
    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(cs))
    yptr = Y + row * N + offs
    tl.store(yptr, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_softplus_kernel[(M,)](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
