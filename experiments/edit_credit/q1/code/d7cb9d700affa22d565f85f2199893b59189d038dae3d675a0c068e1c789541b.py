import torch
import triton
import triton.language as tl


@triton.jit
def _identity_copy(src, dst, L, BLK: tl.constexpr):
    offs = tl.arange(0, BLK)
    tl.store(dst + offs, tl.load(src + offs), mask=offs < L)


@triton.jit
def _axis_and_reduce(src, dst, M, R, L, BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_r = tl.arange(0, BLOCK_R)
    acc = tl.full((BLOCK_M,), 1, dtype=tl.int8)
    for rb in tl.range(0, L):
        base_r = rb * BLOCK_R
        for mb in tl.range(0, M):
            m = mb * BLOCK_M
            rowoff = (m + offs_m) * R + (base_r + offs_r)
            msk = (m + offs_m) < M
            vals = tl.load(src + rowoff, mask=msk[:, None], other=1)
            nz = (vals != 0).to(tl.int8)
            acc = acc & tl.min(nz, 1)
    dstoff = (pid * BLOCK_M + offs_m) * L
    tl.store(dst + dstoff, acc.to(dst.dtype.element_ty), mask=(pid * BLOCK_M + offs_m) < M)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        shp = list(x.shape)
        nd = len(shp)
        dev = x.device
        dt = x.dtype
        d = self.dim

        if d >= nd:
            total = 1
            for s in shp:
                total *= s
            out = torch.empty(shp, dtype=dt, device=dev)
            if total > 0:
                _identity_copy[(1,)](x, out, total, BLK=triton.next_power_of_2(total))
            return out

        dd = d % (nd + 1) if d < 0 else d
        a = dd - 1
        R = 1
        for s in shp[a + 1:]:
            R *= s
        R = max(R, 1)
        M = 1
        for s in shp[:a]:
            M *= s
        M = max(M, 1)
        L = shp[a]

        if L == 1:
            total = M * R
            out = torch.empty(shp[:a] + shp[a + 1:], dtype=dt, device=dev)
            if total > 0:
                _identity_copy[(1,)](x, out, total, BLK=triton.next_power_of_2(total))
            return out

        out = torch.empty(shp[:a] + shp[a + 1:], dtype=dt, device=dev)
        if M == 1:
            N = R * L
            b = (x != 0).to(tl.int8)
            acc = tl.min(b, 0)
            _d1_store[(1,)](out, acc, BLK=1)
            return out

        BLOCK_R = min(256, triton.next_power_of_2(R))
        BLOCK_M = min(16, triton.next_power_of_2(M))
        _axis_and_reduce[(triton.cdiv(M, BLOCK_M),)](x, out, M, R, triton.cdiv(L, BLOCK_R), BLOCK_M, BLOCK_R)
        return out


@triton.jit
def _d1_store(dst, acc, BLK: tl.constexpr):
    offs = tl.arange(0, BLK)
    tl.store(dst + offs, acc.to(dst.dtype.element_ty), mask=offs < 1)
