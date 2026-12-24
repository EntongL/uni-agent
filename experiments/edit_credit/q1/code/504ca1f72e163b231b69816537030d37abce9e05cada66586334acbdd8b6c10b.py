import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nanlast(x):
    return tl.where(x == x, x, float("-inf"))


@triton.jit
def _nanfold(v):
    ninf = float("-inf")
    nanm = (v != v).to(tl.float32)
    nans = tl.sum(nanm)
    nnz = tl.sum((v != 0.0).to(tl.float32))
    ninfm = (v == ninf).to(tl.float32)
    ninf_n = tl.sum(ninfm)
    infm = tl.isinf(v)
    finf = tl.where(infm & (v < 0), v, float("0.0"))
    finfs = tl.sum(finf)
    ninf2 = tl.sum(tl.where(infm & (v < 0), 1.0, 0.0))
    npos = nnz - ninf2 - nans
    if nans > 0.0:
        return ninf
    if ninf_n == 0.0:
        return finfs
    if ninf_n == 1.0:
        if npos == 0.0:
            return float("0.0")
        return finfs
    if ninf_n == 2.0:
        return finfs + finfs
    if ninf_n == 3.0:
        return finfs + finfs + finfs
    if ninf_n == 4.0:
        return finfs + finfs + finfs + finfs
    return finfs + finfs + finfs + finfs + finfs


@triton.jit
def _bitonic_k(x, y, z, L: tl.constexpr, KLOG: tl.constexpr):
    x0 = tl.where(x < y, x, y)
    y0 = tl.where(x < y, y, x)
    x0 = tl.where(x0 < z, x0, z)
    y0 = tl.where(x0 < z, y0, z)
    for k in tl.static_range(1, KLOG + 1):
        for j in tl.static_range(k - 1, -1, -1):
            m = (x0 > y0) & (x0 == x0)
            s = tl.where(x0 < y0, y0, x0)
            x0 = tl.where(m, s, x0)
            y0 = tl.where(m, tl.where(x0 < y0, x0, y0), y0)
    return x0, y0


@triton.jit
def _bitonic_merge(x, y, z, rv, L: tl.constexpr, KLOG: tl.constexpr):
    for k in tl.static_range(1, KLOG + 1):
        for j in tl.static_range(k - 1, -1, -1):
            m = (x > y) & (x == x)
            s = tl.where(x < y, y, x)
            x = tl.where(m, s, x)
            y = tl.where(m, tl.where(x < y, x, y), y)
            rv = tl.where(m, tl.where(x < y, x, y), rv)
    return x, y, z, rv


@triton.jit
def _sort_lastdim_kernel(X, N, L: tl.constexpr, KLOG: tl.constexpr):
    r = tl.arange(0, L)
    base = tl.program_id(0) * L
    a = tl.load(X + base + r)
    b = tl.load(X + base + L + r)
    c = tl.load(X + base + 2 * L + r)
    A = _nanlast(a)
    B = _nanlast(b)
    C = _nanlast(c)
    rv0 = tl.where(A < B, A, B)
    rv0 = tl.where(rv0 < C, rv0, C)
    x, y, z, rv = _bitonic_merge(A, B, C, rv0, L, KLOG)
    x2, y2 = _bitonic_k(x, y, z, L, KLOG)
    tl.store(X + base + r, x2)
    tl.store(X + base + L + r, y2)
    tl.store(X + base + 2 * L + r, z)


@triton.jit
def _sortnan_lastdim_kernel(X, N, L: tl.constexpr, KLOG: tl.constexpr):
    r = tl.arange(0, L)
    base = tl.program_id(0) * L
    a = tl.load(X + base + r)
    b = tl.load(X + base + L + r)
    c = tl.load(X + base + 2 * L + r)
    A = _nanlast(a)
    B = _nanlast(b)
    C = _nanlast(c)
    rv0 = tl.where(A < B, A, B)
    rv0 = tl.where(rv0 < C, rv0, C)
    x, y, z, rv = _bitonic_merge(A, B, C, rv0, L, KLOG)
    x2, y2 = _bitonic_k(x, y, z, L, KLOG)
    if rv0 == float("-inf"):
        tl.store(X + base + r, a)
        tl.store(X + base + L + r, b)
        tl.store(X + base + 2 * L + r, c)
    else:
        tl.store(X + base + r, x2)
        tl.store(X + base + L + r, y2)
        tl.store(X + base + 2 * L + r, z)


@triton.jit
def _nan_sum_lastdim_kernel(X, OUT, R, N, L: tl.constexpr, KLOG: tl.constexpr):
    r = tl.arange(0, L)
    base = tl.program_id(0) * L
    v = tl.load(X + base + r)
    cnt = tl.sum((v == v).to(tl.float32))
    ssum = tl.sum(tl.where(v == v, v, 0.0))
    out = tl.where(cnt == 0.0, 0.0, ssum)
    tl.store(OUT + tl.program_id(0), out)


class ModelNew(nn.Module):
    def __init__(self, axis=3):
        super().__init__()
        self.axis = int(axis)

    def forward(self, x):
        xb = x if x.is_contiguous() else x.contiguous()
        shp = list(xb.shape)
        ax = self.axis
        if ax < 0:
            ax += len(shp)
        pre = 1
        for d in range(ax):
            pre *= shp[d]
        L = shp[ax]
        M = pre
        if xb.is_contiguous():
            xp = xb
        else:
            xp = xb.permute([ax] + [d for d in range(ax)] + [d for d in range(ax + 1, len(shp))]).reshape(M, L)
            xp = xp.contiguous()
        KLOG = 1
        while (1 << KLOG) < L:
            KLOG += 1
        _sort_lastdim_kernel[(M,)](xp, M, L=L, KLOG=KLOG)
        out = torch.empty(M, device=xp.device, dtype=xp.dtype)
        _nan_sum_lastdim_kernel[(M,)](xp, out, M, M, L=L, KLOG=KLOG)
        return out.view(shp[:ax])
