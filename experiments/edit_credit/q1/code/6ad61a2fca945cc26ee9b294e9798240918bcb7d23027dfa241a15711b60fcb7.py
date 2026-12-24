import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, K,
                         dtype: tl.constexpr,
                         CB: tl.constexpr,
                         CBP: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * K
    ybase = Y + row * K
    cols = tl.arange(0, CB)
    # ---- pass 1: tanh then running max ----
    m = tl.full([CB], float('-inf'), tl.float32)
    for cb in range(CBP):
        offs = cb * CB + cols
        mask = offs < K
        x = tl.load(base + offs, mask=mask, other=float('-inf')).to(tl.float32)
        e2x = tl.exp(2.0 * x)
        xt = 1.0 - 2.0 / (e2x + 1.0)
        m = tl.maximum(m, xt)
    mval = tl.max(m, 0)
    # ---- pass 2: exp(xt - m) and sum ----
    s = tl.zeros([CB], tl.float32)
    for cb in range(CBP):
        offs = cb * CB + cols
        mask = offs < K
        x = tl.load(base + offs, mask=mask, other=float('-inf')).to(tl.float32)
        e2x = tl.exp(2.0 * x)
        xt = 1.0 - 2.0 / (e2x + 1.0)
        e = tl.exp(xt - mval)
        s = s + tl.where(mask, e, 0.0)
    ssum = tl.sum(s, 0)
    # ---- pass 3: store normalized ----
    for cb in range(CBP):
        offs = cb * CB + cols
        mask = offs < K
        x = tl.load(base + offs, mask=mask, other=float('-inf')).to(tl.float32)
        e2x = tl.exp(2.0 * x)
        xt = 1.0 - 2.0 / (e2x + 1.0)
        y = (tl.exp(xt - mval) / ssum).to(dtype)
        tl.store(ybase + offs, y, mask=mask)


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
        CB = 64
        CBP = triton.cdiv(K, CB)
        grid = (N,)
        _tanh_softmax_kernel[grid](X, Y, K, dtype=X.dtype, CB=CB, CBP=CBP)
        if ndim == 4:
            return Y.view(b, c, h, w)
        if ndim == 3:
            return Y.view(b, c, w)
        return Y.view(b, c)
