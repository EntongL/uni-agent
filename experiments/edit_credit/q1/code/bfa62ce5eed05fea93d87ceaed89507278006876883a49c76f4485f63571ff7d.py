import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ge_threshold_flag_kernel(X, MASK, IDX, N, thr,
                              P: tl.constexpr, Q: tl.constexpr, Q2: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, P * Q)
    row = pid * N + offs
    m = offs < N
    x = tl.load(X + row, mask=m, other=float('-inf'))

    tl.store(MASK + row, x >= thr, mask=m)

    i = x.to(tl.int32, bitcast=True)
    pos = (i & 0x7FFFFFFF) >= 0
    key = tl.where(pos, (i ^ 0x80000000), (i ^ 0xFFFFFFFF))
    key = key + (i & 0x80000000)

    eq = (key == key) & m
    key2 = tl.where(eq, key, 0)
    p = offs // Q2
    q = offs % Q2
    rank = tl.zeros([P * Q], tl.int32)
    for sh in tl.static_range(0, 32, 8):
        b = (key2 >> sh) & 0xFF
        hist = tl.histogram(b, 256)
        cc = tl.cumsum(hist)
        c = cc - 1 - hist
        eqb = (b == b) & m
        rank = rank + tl.where(eqb, tl.sum(tl.where(eqb, p * Q2 + q, 0)), 0)
        rank = rank + tl.where(eqb, tl.sum(tl.where(eqb, c, 0)), 0)
        key2 = key2 ^ b

    tl.store(IDX + row, rank.to(tl.int64), mask=m)


class ModelNew(nn.Module):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.to(torch.float32)
        R = x.numel() // x.shape[-1]
        N = x.shape[-1]
        dev = x.device
        mask_flat = torch.empty((x.numel(),), dtype=torch.bool, device=dev)
        idx_flat = torch.empty((x.numel(),), dtype=torch.int64, device=dev)
        _ge_threshold_flag_kernel[(R,)](x, mask_flat, idx_flat, N, self.threshold,
                                        P=16, Q=16, Q2=16)
        return mask_flat.view(x.shape), idx_flat.view(x.shape)
