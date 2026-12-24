import torch
import triton
import triton.language as tl


@triton.jit
def _identity_copy(src, dst, L, BLK: tl.constexpr):
    offs = tl.arange(0, BLK)
    tl.store(dst + offs, tl.load(src + offs), mask=offs < L)


@triton.jit
def _d1_reduce(src, dst, N, BLK: tl.constexpr):
    offs = tl.arange(0, BLK)
    m = offs < N
    nz = (tl.load(src + offs, mask=m, other=1) != 0).to(tl.int8)
    tl.store(dst, tl.min(nz, 0).to(dst.dtype.element_ty))


@triton.jit
def _d2_reduce(src, dst, M, R, L, BM: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_r = tl.arange(0, BR)
    acc = tl.full((BM,), 1, dtype=tl.int8)
    for mb in tl.range(0, M):
        m = mb * BM
        rowoff = (m + offs_m) * R
        mm = (m + offs_m) < M
        for rb in tl.range(0, L):
            vals = tl.load(src + rowoff + (rb * BR + offs_r), mask=mm[:, None], other=1)
            nz = (vals != 0).to(tl.int8)
            acc = acc & tl.min(nz, 1)
    ddst = (pid * BM + offs_m) * R
    tl.store(dst + ddst, acc.to(dst.dtype.element_ty), mask=(pid * BM + offs_m) < M)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        d = self.dim
        shp = list(x.shape)
        nd = len(shp)
        dt = x.dtype
        dev = x.device
        if d >= nd:
            total = 1
            for s in shp:
                total *= s
            out = torch.empty(shp, dtype=dt, device=dev)
            if total > 0:
                _identity_copy[(1,)](x, out, total, BLK=triton.next_power_of_2(total))
            return out
        d = d % (nd + 1) if d < 0 else d
        if d == 0:
            total = 1
            for s in shp:
                total *= s
            out = torch.empty(shp, dtype=dt, device=dev)
            if total > 0:
                _identity_copy[(1,)](x, out, total, BLK=triton.next_power_of_2(total))
            return out
        a = d - 1
        R = 1
        for s in shp[a + 1:]:
            R *= s
        R = max(R, 1)
        M = 1
        for s in shp[:a]:
            M *= s
        M = max(M, 1)
        L = shp[a]
        out_shape = shp[:a] + shp[a + 1:]
        out = torch.empty(out_shape, dtype=dt, device=dev)
        if L == 1:
            total = M * R
            if total > 0:
                _identity_copy[(1,)](x, out, total, BLK=triton.next_power_of_2(total))
            return out
        if M == 1:
            N = R * L
            _d1_reduce[(1,)](x, out, N, BLK=triton.next_power_of_2(max(1, N)))
            return out
        BR = min(256, triton.next_power_of_2(R))
        BM = min(16, triton.next_power_of_2(M))
        _d2_reduce[(triton.cdiv(M, BM),)](x, out, M, R, triton.cdiv(L, BR), BM, BR)
        return out
