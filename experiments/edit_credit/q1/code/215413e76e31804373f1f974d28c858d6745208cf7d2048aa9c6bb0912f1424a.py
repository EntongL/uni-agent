import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, CB: tl.constexpr):
    # gridDim.x = N (rows, must be <= 65535: NPU maps this to coreDim)
    # gridDim.y = CB (3 disjoint tiles, one per column / row) -> coreBlock, unconstrained.
    # A tile is a full column (3 elements); contiguous along N, CB==3 so CBP==1 (no mask).
    # Reductions over the 3-element tile use vectorized tl.max / tl.sum.
    row = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tl.arange(0, CB)
    base = X + tile + offs * 3            # col-contiguous rows, contiguous stride 1
    ybase = Y + tile + offs * 3
    x = tl.load(base + row)               # [CB] real row elements
    xt = 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)   # tanh(x)
    mval = tl.max(xt, 0)                   # scalar: row max
    e = tl.exp(xt - mval)                  # [CB]
    ssum = tl.sum(e, 0)                    # scalar: row sum
    y = e / ssum
    tl.store(ybase + row, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        ndim = x.dim()
        if ndim == 4:
            b, c, h, w = x.shape
        elif ndim == 3:
            b, c, w = x.shape
            h = 1
        else:
            b, c = x.shape
            h = 1
            w = 1
        K = c
        N = x.numel() // K
        X = x.contiguous().view(N, K)
        Y = torch.empty_like(X)
        CB = K
        grid = (N, CB)
        _tanh_softmax_kernel[grid](X, Y, CB=CB)
        if ndim == 4:
            return Y.view(b, c, h, w)
        if ndim == 3:
            return Y.view(b, c, w)
        return Y.view(b, c)
