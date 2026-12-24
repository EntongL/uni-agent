import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bitonic_sort_lastdim_kernel(X, N, L: tl.constexpr, KLOG: tl.constexpr):
    r = tl.arange(0, L)
    base = tl.program_id(0) * L
    vals = tl.load(X + base + r)
    neginf = tl.full((1,), float("-inf"), tl.float32)
    for k in tl.static_range(1, KLOG + 1):
        kbase = 1 << k
        for j in tl.static_range(k - 1, -1, -1):
            jj = 1 << j
            up = (r >> k) & 1
            upm = tl.where(up == 0, 1, 0)
            upv = tl.where(up == 0, vals, tl.sum(neginf))
            p2 = r ^ jj
            lo2 = tl.min(r, p2)
            hi2 = tl.max(r, p2)
            v2 = tl.load(X + base + p2)
            cmp_lo = tl.where((upv == v2) | ((upv < v2) & (upm == 1)), 1, 0)
            cmp_hi = tl.where((upv == v2) | ((upv > v2) & (upm == 1)), 1, 0)
            cmp = tl.where((r == lo2) | ((r == hi2) & (upm == 1)), cmp_lo, cmp_hi)
            vals = tl.where(cmp == 1, v2, vals)
    tl.store(X + base + r, vals)


@triton.jit
def _nan_sum_lastdim_kernel(X, OUT, R, N, L: tl.constexpr, KLOG: tl.constexpr):
    r = tl.arange(0, L)
    base = tl.program_id(0) * L
    v = tl.load(X + base + r)
    nnm = tl.where(tl.isnan(v), 0.0, 1.0)
    cnt = tl.sum(nnm)
    ssum = tl.sum(tl.where(nnm == 1.0, v, 0.0))
    nsum = tl.sum(tl.where(nnm == 0.0, v, 0.0))
    out = tl.where(cnt == 0, 0.0, tl.where(cnt == L, ssum, ssum - nsum))
    out = tl.where(cnt == 0, 0.0, out)
    tl.store(OUT + tl.program_id(0), out)


class ModelNew(nn.Module):
    def __init__(self, axis=3):
        super().__init__()
        self.axis = int(axis)

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        ax = self.axis
        if ax < 0:
            ax += ndim
        M = 1
        for i in range(ax):
            M *= x.size(i)
        L = int(x.size(ax))
        for i in range(ax + 1, ndim):
            M *= x.size(i)
        N = M * L
        if L == 1:
            out = x.sum(dim=ax, keepdim=True)
            return out.squeeze(ax)
        KLOG = 1
        while (1 << KLOG) < L:
            KLOG += 1
        _bitonic_sort_lastdim_kernel[(M,)](x, N, L=L, KLOG=KLOG)
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        _nan_sum_lastdim_kernel[(M,)](x, out, M, N, L=L, KLOG=KLOG)
        return out.view([x.size(i) for i in range(ax)])
