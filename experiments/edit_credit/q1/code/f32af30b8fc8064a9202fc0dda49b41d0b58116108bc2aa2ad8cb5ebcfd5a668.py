import torch
import triton
import triton.language as tl

BS: tl.constexpr = 256


@triton.jit
def _add(x_ptr, y_ptr, c_ptr, numel, NBLK):
    pid = tl.program_id(0)
    off = pid * BS + tl.arange(0, BS)
    m = off < numel
    v = tl.load(x_ptr + off, mask=m, other=0.0) + tl.load(y_ptr + off, mask=m, other=0.0)
    tl.store(c_ptr + off, v, mask=m)


@triton.jit
def _local(c_ptr, csum_ptr, cct_ptr, numel, NBLK):
    pid = tl.program_id(0)
    off = pid * BS + tl.arange(0, BS)
    m = off < numel
    v = tl.load(c_ptr + off, mask=m, other=0.0)
    isf = (v == v) & m
    f = tl.where(isf, 1.0, 0.0)
    g = tl.where(isf, v, 0.0)
    cp = tl.cumsum(f, 0) - f
    t = tl.sum(g, 0) + tl.sum(cp, 0)
    tl.store(csum_ptr + pid, tl.sum(g, 0))
    tl.store(cct_ptr + pid, tl.sum(cp, 0))
    tl.store(c_ptr + off, tl.where(m, tl.where(v == v, v, t), 0.0), mask=m)


@triton.jit
def _combine(csum_ptr, cct_ptr, out_ptr, NBLK):
    pid = tl.program_id(0)
    r = tl.arange(0, BS)
    mm = r < NBLK
    s = tl.load(csum_ptr + r, mask=mm, other=0.0)
    ct = tl.load(cct_ptr + r, mask=mm, other=0.0)
    f = tl.where(mm, 1.0, 0.0)
    cp = tl.cumsum(f, 0) - f
    tot = tl.sum(s, 0) + tl.sum(cp, 0)
    tl.store(out_ptr + pid, tot)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = torch.add(x, y)
        nd = x.dim()
        numel = x.numel()
        dt = x.dtype
        dev = x.device
        k = self.scalar
        kk = nd if k is None else (k + nd if k < 0 else k)
        if numel == 0:
            return torch.empty(x.shape[:kk] + (1,), dtype=dt, device=dev)
        if numel == 1:
            a = x.reshape(1).contiguous()
            b = y.reshape(1).contiguous()
            o = torch.empty(1, dtype=dt, device=dev)
            _add[(1,)](a, b, o, 1, 1)
            if kk == 0:
                return o.reshape(x.shape)
            if kk == nd:
                return o.reshape(())
            return o.reshape(x.shape[:kk] + (1,))
        a = x.reshape(numel).contiguous()
        NBLK = triton.cdiv(numel, BS)
        csum = torch.empty(NBLK, dtype=dt, device=dev)
        cct = torch.empty(NBLK, dtype=dt, device=dev)
        _local[(NBLK,)](a, csum, cct, numel, NBLK)
        if kk == 0:
            return a.reshape(x.shape)
        o = torch.empty(1, dtype=dt, device=dev)
        _combine[(1,)](csum, cct, o, NBLK)
        if kk == nd:
            return o.reshape(())
        return o.reshape(x.shape[:kk] + (1,))
