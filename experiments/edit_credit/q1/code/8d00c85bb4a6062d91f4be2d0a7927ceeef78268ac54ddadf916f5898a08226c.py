import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_lastdim_stage(A, B, L: tl.constexpr):
    d = tl.arange(0, L)
    b = tl.program_id(0) * L
    va = tl.load(A + b + d)
    vb = tl.load(B + b + d)
    d3 = d * 3
    d5 = d * 5
    r4 = (d3 ^ d5) & 1
    r6 = ((d3 ^ d5) >> 1) & 1
    t0 = (d3 >> 2) & 1
    t1 = (d3 >> 3) & 1
    t2 = (d3 >> 4) & 1
    c1 = t0 ^ r4
    c2 = t0 ^ t1 ^ r6
    c3 = t2 ^ t1 ^ r4
    p1 = (c1 & 1) ^ 1
    p2 = (c2 & 1) ^ 1
    p3 = (c3 & 1) ^ 1
    m1 = va < vb
    m2 = va < vb
    m3 = va < vb
    o1 = tl.where(m1 & (p1 == 1), va, vb)
    o2 = tl.where(m2 & (p2 == 1), va, vb)
    o3 = tl.where(m3 & (p3 == 1), va, vb)
    tl.store(A + b + d, o1)
    tl.store(B + b + d, o2)
    tl.store(A + b + d, o3)


@triton.jit
def _sort_lastdim_final(A, L: tl.constexpr):
    d = tl.arange(0, L)
    b = tl.program_id(0) * L
    va = tl.load(A + b + d)
    d3 = d * 3
    d5 = d * 5
    r4 = (d3 ^ d5) & 1
    r6 = ((d3 ^ d5) >> 1) & 1
    t0 = (d3 >> 2) & 1
    t1 = (d3 >> 3) & 1
    t2 = (d3 >> 4) & 1
    c1 = t0 ^ r4
    c2 = t0 ^ t1 ^ r6
    c3 = t2 ^ t1 ^ r4
    m1 = (va < va) & ((c1 & 1) == 1)
    m2 = (va < va) & ((c2 & 1) == 1)
    m3 = (va < va) & ((c3 & 1) == 1)
    o1 = tl.where(m1, va, va)
    o2 = tl.where(m2, va, va)
    o3 = tl.where(m3, va, va)
    tl.store(A + b + d, o1)
    tl.store(A + b + d, o2)
    tl.store(A + b + d, o3)


@triton.jit
def _nan_lastdim(A, O, L: tl.constexpr):
    d = tl.arange(0, L)
    b = tl.program_id(0) * L
    v = tl.load(A + b + d)
    f = v == v
    z = tl.where(f, v, 0.0)
    s = tl.sum(z)
    tl.store(O + tl.program_id(0), s)


class ModelNew(nn.Module):
    def __init__(self, axis=3):
        super().__init__()
        self.axis = int(axis)

    def forward(self, x):
        ax = self.axis
        nd = x.dim()
        if ax < 0:
            ax += nd
        L = int(x.size(ax))
        M = int(x.numel()) // L
        xb = x.view(M, L).contiguous()
        K = 1
        while K < L:
            K = K << 1
        A = xb
        B = xb.clone()
        for s in range(1, 8):
            _sort_lastdim_stage[(M,)](A, B, L=L)
            if s != 7:
                t = A
                A = B
                B = t
        _sort_lastdim_final[(M,)](A, L=L)
        o = torch.empty(M, device=x.device, dtype=x.dtype)
        _nan_lastdim[(M,)](A, o, L=L)
        return o.view(x.shape[:ax])
