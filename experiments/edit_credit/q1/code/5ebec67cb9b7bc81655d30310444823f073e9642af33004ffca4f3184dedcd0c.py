import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_kernel(X, Out,
                      B, C, HW,
                      BLOCK_HW: tl.constexpr):
    # X: (B, C, HW) contiguous. mean over dim1 (C). Out: (B, C, HW)
    b = tl.program_id(0)
    base = b * C * HW
    for hw0 in tl.range(0, HW, BLOCK_HW):
        offs = hw0 + tl.arange(0, BLOCK_HW)
        m = offs < HW
        acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        for c in tl.static_range(C):
            val = tl.load(X + base + c * HW + offs, mask=m, other=0.0)
            acc += val
        acc = acc / C
        for c in tl.static_range(C):
            tl.store(Out + base + c * HW + offs, acc.to(Out.dtype.element_ty), mask=m)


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
        # 2D block (C, BLOCK_HW): row c, col hw
        cidx = tl.arange(0, C)
        ptrs = M + base + cidx[:, None] * HW + offs[None, :]
        mask2 = m[None, :]
        vals = tl.load(ptrs, mask=mask2, other=float('-inf'))
        mx = tl.max(vals, 0)  # (BLOCK_HW,)
        e = tl.exp(vals - mx[None, :])
        s = tl.sum(e, 0)      # (BLOCK_HW,)
        r = e / s[None, :]
        optrs = Out + base + cidx[:, None] * HW + offs[None, :]
        tl.store(optrs, r.to(Out.dtype.element_ty), mask=mask2)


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
