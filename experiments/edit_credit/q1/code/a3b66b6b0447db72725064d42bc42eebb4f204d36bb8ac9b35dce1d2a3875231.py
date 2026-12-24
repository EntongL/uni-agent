import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_row(X, Out, R, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    base = row * K
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(X + base + offs, mask=mask, other=-1e30)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    p = e / s
    tl.store(Out + base + offs, tl.cos(p), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        ndim = x.dim()
        R = 1
        for i in range(ndim - 1):
            R = R * x.shape[i]
        K = x.shape[-1]
        BLOCK_K = triton.next_power_of_2(K)
        _softmax_cos_row[(R,)](x, out, R, K, BLOCK_K=BLOCK_K)
        return out
