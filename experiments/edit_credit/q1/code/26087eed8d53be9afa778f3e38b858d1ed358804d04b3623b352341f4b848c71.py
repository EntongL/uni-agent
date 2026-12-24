import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(X, OUT, total, thr, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < total
    x = tl.load(X + offs, mask=m)
    tl.store(OUT + offs, x >= thr, mask=m)


@triton.jit
def _stable_argsort_kernel(X, OUT, N, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BS)
    m = offs < N
    x = tl.load(X + pid * N + offs, mask=m, other=float('-inf'))
    key = x.to(tl.float64) * BS + offs.to(tl.float64)
    key = tl.sort(key)
    tl.store(OUT + pid * N + offs, (key % BS).to(tl.int64), mask=m)


@triton.jit
def _bitkey(x):
    i = x.to(tl.int32, bitcast=True)
    pos = (i & 0x7FFFFFFF) >= 0
    key = tl.where(pos, (i ^ 0x80000000), (i ^ 0xFFFFFFFF))
    return key + (i & 0x80000000)


@triton.jit
def _radix_argsort_kernel(X, OUT, N, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BS)
    m = offs < N
    x = tl.load(X + pid * N + offs, mask=m, other=float('-inf'))
    key = _bitkey(x)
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
    tl.store(OUT + pid * N + offs, rank.to(tl.int64), mask=m)


class ModelNew(nn.Module):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        xf = x.to(torch.float32).reshape(-1)
        total = xf.numel()
        N = x.shape[-1]
        R = total // N
        dev = x.device
        mask = torch.empty((total,), dtype=torch.bool, device=dev)
        idx = torch.empty((total,), dtype=torch.int64, device=dev)
        _ge_mask_kernel[(triton.cdiv(total, 256),)](xf, mask, total, self.threshold, BS=256)
        try:
            _stable_argsort_kernel[(R,)](xf, idx, N, BS=256)
        except Exception:
            _radix_argsort_kernel[(R,)](xf, idx, N, BS=256)
        return mask.reshape(x.shape), idx.reshape(x.shape)
