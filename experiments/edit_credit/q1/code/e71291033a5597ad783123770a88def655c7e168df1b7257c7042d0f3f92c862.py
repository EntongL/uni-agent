import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float("nan"))

    # x = torch.isnan(x).float()  ->  1.0 where finite, 0.0 where NaN
    val = tl.where(tl.isinf(x) | (x != x), 0.0, 1.0)
    val = tl.where(mask, val, float("-inf"))

    # online softmax over the row
    m = tl.max(val, 0)
    p = tl.exp(val - m)
    s = tl.sum(p, 0)
    out = p / s
    out = tl.where(mask, out, 0.0)

    tl.store(Y + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        N = self.in_features
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _isnan_softmax_kernel[(x.shape[0],)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
