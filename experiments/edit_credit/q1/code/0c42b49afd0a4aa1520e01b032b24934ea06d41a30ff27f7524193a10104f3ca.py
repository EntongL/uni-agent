import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cmp_op(lv, rv, dirf):
    gt = lv > rv
    lt = lv < rv
    ge = lv >= rv
    le = lv <= rv
    gtl = (gt | lt) & (lv == lv)
    lel = (le | ge) & (lv == lv)
    if dirf == 0:
        return gtl
    return lel


@triton.jit
def _cmp_mask(v, rv, dirf, L: tl.constexpr):
    if dirf == 0:
        return (v > rv) & (v == v)
    return (v <= rv) & (v == v)


@triton.jit
def _sort_op(xv, yv, rv, dirf):
    if dirf == 0:
        return tl.where(xv < yv, xv, yv)
    return tl.where(xv > yv, xv, yv)


@triton.jit
def _swap_op(xv, yv, rv, dirf):
    if dirf == 0:
        return tl.where(xv < yv, yv, xv)
    return tl.where(xv > yv, yv, xv)


@triton.jit
def _bitonic_merge(x, y, rv, dirf, L: tl.constexpr, KLOG: tl.constexpr):
    for k in tl.static_range(1, KLOG + 1):
        for j in tl.static_range(k - 1, -1, -1):
            m = _cmp_mask(x, y, dirf, L)
            s = _swap_op(x, y, rv, dirf)
            x = tl.where(m, s, x)
            y = tl.where(m, _sort_op(x, y, rv, dirf), y)
            rv = tl.where(m, _sort_op(x, y, rv, dirf), rv)


@triton.jit
def _bitonic_sort_k(x, y, rv, dirf, L: tl.constexpr, KLOG: tl.constexpr):
    if dirf == 0:
        x0 = tl.where(_cmp_op(x, y, dirf), x, y)
        y0 = tl.where(_cmp_op(x, y, dirf), y, x)
        rv0 = tl.where(_cmp_op(x, y, dirf), y, x)
    else:
        x0 = tl.where(_cmp_op(x, y, dirf), x, y)
        y0 = tl.where(_cmp_op(x, y, dirf), y, x)
        rv0 = tl.where(_cmp_op(x, y, dirf), x, y)
    _bitonic_merge(x0, y0, rv0, dirf, L, KLOG)


@triton.jit
def _sort_stage(A, B, C, M, KLOG: tl.constexpr, L: tl.constexpr):
    idx = tl.arange(0, M)
    a = tl.load(A + idx)
    b = tl.load(B + idx)
    c = tl.load(C + idx)
    a0 = tl.where(a == a, a, 0.0)
    b0 = tl.where(b == b, b, 0.0)
    c0 = tl.where(c == c, c, 0.0)
    rv0 = tl.where(a0 < b0, a0, b0)
    rv0 = tl.where(c0 < rv0, c0, rv0)
    _bitonic_sort_k(a0, b0, rv0, 0, L, KLOG)
    tl.store(A + idx, a0)
    tl.store(B + idx, b0)
    tl.store(C + idx, c0)


@triton.jit
def _nansum_stage(A, B, C, O, L: tl.constexpr):
    idx = tl.arange(0, L)
    a = tl.load(A + idx)
    b = tl.load(B + idx)
    c = tl.load(C + idx)
    s = tl.where(a == a, a, 0.0)
    s += tl.where(b == b, b, 0.0)
    s += tl.where(c == c, c, 0.0)
    s2 = tl.sum(s)
    tl.store(O + tl.program_id(0), s2)


class ModelNew(nn.Module):
    def __init__(self, axis=3):
        super().__init__()
        self.axis = int(axis)

    def forward(self, x):
        if x.is_contiguous():
            xb = x
        else:
            xb = x.contiguous()
        shp = list(xb.shape)
        M = int(xb.numel()) // shp[self.axis]
        L = shp[self.axis]
        Ml = M * L
        xb2 = xb.view(Ml)
        a = xb2.view(M, L).t()
        b = xb2.view(M, L).t()
        c = xb2.view(M, L).t()
        A = a.reshape(M)
        B = b.reshape(M)
        C = c.reshape(M)
        A = A.clone()
        B = B.clone()
        C = C.clone()
        KLOG = 1
        while (1 << KLOG) < L:
            KLOG += 1
        for _ in range(KLOG):
            _sort_stage[(M,)](A, B, C, M, KLOG, L)
        out = torch.zeros(M, device=xb.device, dtype=xb.dtype)
        _nansum_stage[(M,)](A, B, C, out, L)
        outv = out.view(shp[:self.axis])
        return outv
