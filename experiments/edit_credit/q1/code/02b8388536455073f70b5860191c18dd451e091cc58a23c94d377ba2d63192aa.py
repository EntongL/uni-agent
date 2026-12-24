import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_pool_k(X, OUT, lambd, ks, stride, C, L, Lout, NO,
               BT: tl.constexpr, KSP: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (C * NO)
    rem = pid % (C * NO)
    c = rem // NO
    o = rem % NO
    it = tl.arange(0, BT)
    kk = tl.arange(0, KSP)
    j = o * BT + it
    jv = (j < Lout) & (it < stride)
    lo = j * stride
    hi = lo + stride
    i = lo[:, None] + kk[None, :]
    ok = (i < hi[:, None]) & (i < L) & jv[:, None]
    v = tl.load(X + (b * C + c) * L + i, mask=ok, other=0.0)
    hs = tl.where((v > lambd) | (v < -lambd), v, 0.0)
    wsum = tl.sum(hs, axis=1)
    cnt = tl.sum(tl.where(hs != 0.0, 1.0, 0.0), axis=1)
    d = tl.where(cnt > 0.0, cnt, 1.0)
    tl.store(OUT + (b * C + c) * Lout + j, wsum / d, mask=(j < Lout) & jv)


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
        NO = (Lout + stride - 1) // stride
        grid = (B * C * NO,)
        _hs_pool_k[grid](x, out, lambd, ks, stride, C, L, Lout, NO,
                         BT=32, KSP=32)
        return out
