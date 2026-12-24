import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, K,
                         CB: tl.constexpr):
    # One program per row; CB == K so the whole row is a single tile (CBP==1,
    # no mask). Reductions use the VECTORIZED tl.max / tl.sum over the row block
    # (canonical Triton softmax), not scalar accumulation.
    row = tl.program_id(0)
    offs = tl.arange(0, CB)
    base = X + row * K
    ybase = Y + row * K
    x = tl.load(base + offs)                       # [CB] real row elements
    xt = 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)       # tanh(x)
    mval = tl.max(xt, 0)                           # scalar: row max
    e = tl.exp(xt - mval)                          # [CB]
    ssum = tl.sum(e, 0)                            # scalar: row sum
    y = e / ssum
    tl.store(ybase + offs, y)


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
        grid = (N,)
        _tanh_softmax_kernel[grid](X, Y, K, CB=CB)
        if ndim == 4:
            return Y.view(b, c, h, w)
        if ndim == 3:
            return Y.view(b, c, w)
        return Y.view(b, c)
