import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, K,
                         CB: tl.constexpr):
    # gridDim.x = K (3 disjoint 3-element column tiles) -> coreDim (<=65535)
    # gridDim.y = CB (16 blocks per tile) -> coreBlock (free)
    # gridDim.z = N (rows) -> coreGrid (free)
    # Each tile is one full K-column row: contiguous along K, CB==3 so CBP==1 (no mask).
    # Row reductions over the 3-element tile use vectorized tl.max / tl.sum.
    col = tl.program_id(0)
    b = tl.program_id(1)
    row = tl.program_id(2)
    offs = tl.arange(0, CB)
    base = X + col + b * K + offs * K * CB
    ybase = Y + col + b * K + offs * K * CB
    x = tl.load(base + row)                        # [CB] real row elements
    xt = 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)       # tanh(x)
    mval = tl.max(xt, 0)                           # scalar: row max
    e = tl.exp(xt - mval)                          # [CB]
    ssum = tl.sum(e, 0)                            # scalar: row sum
    y = e / ssum
    tl.store(ybase + row, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        K = x.shape[1]
        N = x.numel() // K
        X = x.contiguous().view(N, K)
        Y = torch.empty_like(X)
        CB = K
        CBP = 16
        grid = (K, CBP, N)
        _tanh_softmax_kernel[grid](X, Y, K, CB=CB)
        return Y.view(x.shape)
