import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * K
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    e2x = tl.exp(2.0 * x)
    xt = 1.0 - 2.0 / (e2x + 1.0)
    m = tl.max(xt, 0)
    e = tl.exp(xt - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    y = e / s
    y = tl.where(mask, y, 0.0)
    tl.store(Y + row * K + offs, y, mask=mask)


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
        X = x.contiguous().view(-1, K)
        Y = torch.empty_like(X)
        BLOCK_SIZE = triton.next_power_of_2(K)
        grid = (X.shape[0],)
        _tanh_softmax_kernel[grid](X, Y, K, BLOCK_SIZE=BLOCK_SIZE)
        if ndim == 4:
            return Y.view(b, c, h, w)
        if ndim == 3:
            return Y.view(b, c, w)
        return Y.view(b, c)
