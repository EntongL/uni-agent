import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_pool_k(X, OUT, lambd, ks, stride, C, L, Lout, NO,
               BN: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (C * NO)
    rem = pid % (C * NO)
    c = rem // NO
    o = rem % NO
    j = o * BN + tl.arange(0, BN)
    jv = j < Lout
    lo = j * stride
    hi = lo + stride
    acc = tl.zeros((BN,), dtype=X.dtype.element_ty)
    cnt = tl.zeros((BN,), dtype=X.dtype.element_ty)
    base = X + b * (C * L) + c * L
    for k in tl.range(0, ks):
        i = lo + k
        inb = (i < hi) & (i < L) & jv
        w = tl.where(inb, 1.0, 0.0)
        v = tl.load(base + i, mask=inb, other=0.0)
        hs = tl.where((v > lambd) | (v < -lambd), v, 0.0)
        acc += w * hs
        cnt += w * tl.where(hs != 0.0, 1.0, 0.0)
    denom = tl.where(cnt > 0.0, cnt, 1.0)
    res = acc / denom
    tl.store(OUT + b * (C * Lout) + c * Lout + j, res, mask=jv)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.ks = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        B, C, L = x.shape
        lambd = self.lambd
        ks = self.ks
        stride = self.stride
        Lout = (L - ks) // stride + 1
        out = torch.empty((B, C, Lout), dtype=x.dtype, device=x.device)

        BN = 32
        NO = (Lout + BN - 1) // BN
        grid = (B * C * NO,)
        _hs_pool_k[grid](x, out, lambd, ks, stride, C, L, Lout, NO, BN=BN)
        return out
