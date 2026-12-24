import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, N, K,
                         ROWS_PER: tl.constexpr,
                         CB: tl.constexpr,
                         CBP: tl.constexpr):
    pid = tl.program_id(0)
    r0 = pid * ROWS_PER
    cols = tl.arange(0, CBP)
    cbase = tl.arange(0, CB)
    for cb in range(CBP):
        cb_off = cb * CB
        # ---- pass 1: tanh, running max, running sum-of-exp ----
        m = float('-inf')
        s = 0.0
        for rr in range(ROWS_PER):
            row = r0 + rr
            mrow = float('-inf')
            srow = 0.0
            for cc in range(CB):
                c = cb_off + cc
                mask = (c < K) & (row < N)
                x = tl.load(X + row * K + c, mask=mask, other=float('-inf'))
                e2x = tl.exp(2.0 * x)
                xt = 1.0 - 2.0 / (e2x + 1.0)
                e = tl.exp(xt)
                mrow = tl.maximum(mrow, xt)
                srow += e
            m = tl.maximum(m, mrow)
            s += srow
        # ---- pass 2: rescale + normalize ----
        for rr in range(ROWS_PER):
            row = r0 + rr
            for cc in range(CB):
                c = cb_off + cc
                mask = (c < K) & (row < N)
                x = tl.load(X + row * K + c, mask=mask, other=float('-inf'))
                e2x = tl.exp(2.0 * x)
                xt = 1.0 - 2.0 / (e2x + 1.0)
                y = tl.exp(xt - m) / s
                tl.store(Y + row * K + c, y, mask=mask)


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
        CB = 256
        CBP = triton.cdiv(K, CB)
        ROWS_PER = 64
        grid = (triton.cdiv(N, ROWS_PER),)
        _tanh_softmax_kernel[grid](X, Y, N, K,
                                   ROWS_PER=ROWS_PER,
                                   CB=CB,
                                   CBP=CBP)
        if ndim == 4:
            return Y.view(b, c, h, w)
        if ndim == 3:
            return Y.view(b, c, w)
        return Y.view(b, c)
