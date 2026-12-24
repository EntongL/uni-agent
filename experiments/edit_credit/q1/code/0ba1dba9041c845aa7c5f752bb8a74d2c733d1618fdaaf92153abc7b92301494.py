import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, K, R, BLOCK_SIZE: tl.constexpr):
    # X is (R, K); normalize over the R rows for each column index.
    # grid = (R, K): program (r, c) normalizes the r-th value of column c.
    r = tl.program_id(0)
    c = tl.program_id(1)
    rows = tl.arange(0, BLOCK_SIZE)
    mask = rows < R
    x = tl.load(X + rows * K + c, mask=mask, other=float("-inf"))
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    denom = tl.sum(e, axis=0)
    res = tl.cos(e / denom)
    tl.store(Out + r * K + c, res)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        R, K = x.shape[0], x.shape[1]
        BLOCK_SIZE = triton.next_power_of_2(R)
        _softmax_cos_kernel[(R, K)](x, out, K, R, BLOCK_SIZE=BLOCK_SIZE)
        return out
