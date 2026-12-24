import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(X, OUT, N, thr, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    tl.store(OUT + offs, x >= thr, mask=m)


@triton.jit
def _argsort_kernel(X, OUT, N, BS: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * N
    offs = tl.arange(0, BS)
    m = offs < N
    x = tl.load(X + row + offs, mask=m, other=float('-inf'))

    i = x.to(tl.int32, bitcast=True)
    neg = (i & 0x80000000) != 0
    key = tl.where(neg, (i ^ 0xFFFFFFFF), (i ^ 0x80000000))
    key = key + (i & 0x80000000)

    eq = (key == key) & m
    key2 = tl.where(eq, key, 0)
    rank = tl.zeros([BS], tl.int32)
    for sh in tl.static_range(0, 32, 8):
        b = (key2 >> sh) & 0xFF
        hist = tl.histogram(b, 256)
        cc = tl.cumsum(hist)
        c = cc - 1 - hist
        eqb = (b == b) & m
        rank = rank + tl.where(eqb, tl.sum(tl.where(eqb, offs, 0)), 0)
        rank = rank + tl.where(eqb, tl.sum(tl.where(eqb, c, 0)), 0)
        key2 = key2 ^ b

    tl.store(OUT + row + offs, rank.to(tl.int64), mask=m)


class ModelNew(nn.Module):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.to(torch.float32)
        N = x.numel()
        R = x.shape[0]
        dev = x.device
        mask = torch.empty((N,), dtype=torch.bool, device=dev)
        idx = torch.empty((N,), dtype=torch.int64, device=dev)
        _ge_mask_kernel[(triton.cdiv(N, 256),)](x, mask, N, self.threshold, BS=256)
        _argsort_kernel[(R,)](x, idx, N, BS=256)
        return mask.view(x.shape), idx.view(x.shape)
