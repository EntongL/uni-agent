import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_sort3(xp, yp, M, n, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK)
    mask = offs < n
    base = pid * n
    vals = tl.load(xp + base + offs, mask=mask)
    r = tl.reshape(vals, (1, BLK))
    _, v1 = tl.sort(r, dim=1, descending=False)
    v1 = tl.reshape(v1, (BLK,))
    tl.store(yp + base + offs, v1, mask=mask)


@triton.jit
def _k_sort2(xp, yp, M, n, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK)
    mask = offs < n
    base = pid * n
    vals = tl.load(xp + base + offs, mask=mask)
    r = tl.reshape(vals, (1, BLK))
    _, v1 = tl.sort(r, dim=1, descending=False)
    v1 = tl.reshape(v1, (BLK,))
    tl.store(yp + base + offs, v1, mask=mask)


@triton.jit
def _k_sort1(xp, yp, M, n, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK)
    mask = offs < n
    base = pid * M
    vals = tl.load(xp + base + offs, mask=mask)
    r = tl.reshape(vals, (1, BLK))
    _, v1 = tl.sort(r, dim=1, descending=False)
    v1 = tl.reshape(v1, (BLK,))
    tl.store(yp + base + offs, v1, mask=mask)


@triton.jit
def _k_sort0(xp, yp, M, n, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK)
    mask = offs < n
    vals = tl.load(xp + offs * M, mask=mask)
    r = tl.reshape(vals, (1, BLK))
    _, v1 = tl.sort(r, dim=1, descending=False)
    v1 = tl.reshape(v1, (BLK,))
    tl.store(yp + offs * M, v1, mask=mask)


@triton.jit
def _k_red(xp, yp, M, n, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK)
    mask = offs < n
    base = pid * n
    v1 = tl.load(xp + base + offs, mask=mask)
    f = tl.where(v1 == 0.0, 0.0, v1)
    f = tl.where(f == -0.0, 0.0, f)
    tl.store(yp + pid, tl.sum(f))


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        a = args[0] if args else kwargs.get("axis", 3)
        if isinstance(a, (list, tuple)):
            a = a[0]
        if isinstance(a, torch.Tensor):
            a = a.reshape(-1)[0].item()
        self.axis = int(a) if a is not None else 3

    def forward(self, x):
        if not x.is_contiguous():
            x = x.contiguous()
        x = x.float()
        nd = x.dim()
        shape = list(x.shape)
        ax = self.axis
        while ax < 0:
            ax += nd
        out_shape = list(shape)
        del out_shape[ax]
        M = 1
        for d in out_shape:
            M *= d
        n = shape[ax]
        neff = 1
        for d in range(nd - 1, ax, -1):
            neff *= d
        BLK = max(32, triton.next_power_of_2(neff))
        y = torch.empty(shape, dtype=x.dtype, device=x.device)
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        SK = {0: _k_sort0, 1: _k_sort1, 2: _k_sort2, 3: _k_sort3}[ax]
        SK[(M,)](x, y, M, n, BLK=BLK, num_warps=8)
        _k_red[(M,)](y, out, M, n, BLK=BLK, num_warps=8)
        if len(out_shape) == 0:
            return out.reshape(())
        return out.reshape(out_shape)
