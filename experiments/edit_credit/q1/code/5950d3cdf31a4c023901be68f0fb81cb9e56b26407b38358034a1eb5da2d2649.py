import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_kernel(X, Out,
                      B, C, HW,
                      BLOCK_HW: tl.constexpr):
    # X: (B, C, HW) contiguous. Out: (B, C, HW)
    b = tl.program_id(0)
    # mean over dim1 (C) of shape (B, C, HW)
    base = b * C * HW
    for hw0 in tl.range(0, HW, BLOCK_HW):
        offs = hw0 + tl.arange(0, BLOCK_HW)
        m = offs < HW
        acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        for c in tl.static_range(C):
            val = tl.load(X + base + c * HW + offs, mask=m, other=0.0)
            acc += val
        acc = acc / C
        tl.store(Out + base + offs, acc.to(Out.dtype.element_ty), mask=m)


@triton.jit
def _softmax_dim1_kernel(M, Out,
                         B, C, HW,
                         BLOCK_HW: tl.constexpr):
    # M: (B, C, HW) contiguous. softmax over dim1 (C). Out: (B, C, HW)
    b = tl.program_id(0)
    base = b * C * HW
    for hw0 in tl.range(0, HW, BLOCK_HW):
        offs = hw0 + tl.arange(0, BLOCK_HW)
        m = offs < HW
        vals = tl.zeros((C, BLOCK_HW), dtype=tl.float32)
        for c in tl.static_range(C):
            v = tl.load(M + base + c * HW + offs, mask=m, other=float('-inf'))
            vals = tl.where((tl.arange(0, C)[:, None] == c) & m[None, :], v[None, :], vals)
        mx = tl.max(vals, 0)
        e = tl.exp(vals - mx)
        s = tl.sum(e, 0)
        r = e / s
        for c in tl.static_range(C):
            row = tl.sum(tl.where(tl.arange(0, C)[:, None] == c, r[None, :], 0.0), 0)
            tl.store(Out + base + c * HW + offs, row.to(Out.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        orig_shape = x.shape
        B, C = x.shape[0], x.shape[1]
        HW = 1
        for d in x.shape[2:]:
            HW *= d
        x3 = x.reshape(B, C, HW).contiguous()
        mbuf = torch.empty_like(x3)
        BLOCK_HW = 64
        _mean_dim1_kernel[(B,)](x3, mbuf, B, C, HW, BLOCK_HW=BLOCK_HW)
        obuf = torch.empty_like(mbuf)
        _softmax_dim1_kernel[(B,)](mbuf, obuf, B, C, HW, BLOCK_HW=BLOCK_HW)
        return obuf.reshape(orig_shape)
