import torch
import triton
import triton.language as tl


@triton.jit
def _prod_join(v, T: tl.constexpr):
    s = T
    while s > 1:
        h = s // 2
        v = tl.join(v[:, 0:h], v[:, h:2 * h]).permute(0, 2, 1).reshape(v.shape[0], h)
        s = h
    return tl.sum(v, 1)


@triton.jit
def _prod_split(v, T: tl.constexpr):
    r = T
    while r > 1:
        r = r // 2
        w = tl.join(v[:, 0:r], v[:, r:2 * r]).permute(0, 2, 1).reshape(v.shape[0], 2 * r)
        lo, hi = tl.split(w)
        v = lo * hi
    return tl.sum(v, 1)


def _np2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _mp2(x, y):
    p = 1
    while p <= x and p <= y:
        p *= 2
    return p


def _mk(dim, fold):
    if dim == 2:
        @triton.jit
        def k(X, Out, R0, R1, K, T: tl.constexpr, ROWS: tl.constexpr):
            b0 = tl.program_id(0)
            r0 = b0 * ROWS
            rk = tl.arange(0, ROWS)
            rk2 = r0 + rk
            rowmask = rk2 < R0
            rkcol = tl.max(tl.where(rowmask, rk2, -1), 0)
            rkeven = (rkcol // R1) * K
            rksrc = rkcol % R1
            ks = tl.arange(0, T)
            mask = (ks[None, :] < K) & rowmask[:, None]
            ptrs = X + (rkeven[:, None] + rksrc[:, None]) * K + ks[None, :]
            v = tl.load(ptrs, mask=mask, other=1.0)
            p = fold(v, T)
            outrow = r0 + tl.arange(0, ROWS)
            omask = outrow < R0
            for c in tl.static_range(0, T):
                tl.store(Out + outrow * R1 + c, tl.where(omask & (outrow >= c), p, 0.0))
        return k
    if dim == 1:
        @triton.jit
        def k(X, Out, R0, R1, R2, T: tl.constexpr, ROWS: tl.constexpr):
            b0 = tl.program_id(0)
            r0 = b0 * ROWS
            rk = tl.arange(0, ROWS)
            rk2 = r0 + rk
            rowmask = rk2 < R0
            rkcol = tl.max(tl.where(rowmask, rk2, -1), 0)
            rkeven = rkcol * R1
            ks = tl.arange(0, T)
            mask = (ks[None, :] < R1) & rowmask[:, None]
            ptrs = X + (rkeven[:, None] + ks[None, :] * R2)
            v = tl.load(ptrs, mask=mask, other=1.0)
            p = fold(v, T)
            outrow = r0 + tl.arange(0, ROWS)
            omask = outrow < R0
            for c in tl.static_range(0, T):
                tl.store(Out + outrow * R2 + c, tl.where(omask & (outrow >= c), p, 0.0))
        return k
    @triton.jit
    def k(X, Out, R0, R1, R2, T: tl.constexpr, ROWS: tl.constexpr):
        b0 = tl.program_id(0)
        r0 = b0 * ROWS
        rk = tl.arange(0, ROWS)
        rk2 = r0 + rk
        rowmask = rk2 < R1
        rkcol = tl.max(tl.where(rowmask, rk2, -1), 0)
        rksrc = rkcol * R2
        ks = tl.arange(0, T)
        mask = (ks[None, :] < R0) & rowmask[:, None]
        ptrs = X + (ks[None, :] * R1) * R2 + rksrc[:, None]
        v = tl.load(ptrs, mask=mask, other=1.0)
        p = fold(v, T)
        outrow = r0 + tl.arange(0, ROWS)
        omask = outrow < R1
        for c in tl.static_range(0, T):
            tl.store(Out + outrow * R2 + c, tl.where(omask & (outrow >= c), p, 0.0))
    return k


def _launch(kernel, dim, x, R0, R1, R2, P0, P1, T, ROWS):
    out = torch.empty((P0, P1), dtype=x.dtype, device=x.device)
    if dim == 2:
        kernel[(triton.cdiv(R0, ROWS),)](x, out, R0, R1, R2, T=T, ROWS=ROWS)
    elif dim == 1:
        kernel[(triton.cdiv(R0, ROWS),)](x, out, R0, R1, R2, T=T, ROWS=ROWS)
    else:
        kernel[(triton.cdiv(R1, ROWS),)](x, out, R0, R1, R2, T=T, ROWS=ROWS)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        x = x.contiguous()
        R0, R1, R2 = x.shape[0], x.shape[1], x.shape[2]
        if dim == 0:
            P0, P1, K = R1, R2, R0
        elif dim == 1:
            P0, P1, K = R0, R2, R1
        else:
            P0, P1, K = R0, R1, R2
        T = _np2(K)
        ROWS = _mp2(K, P0)
        kernel = _mk(dim, _prod_join)
        return _launch(kernel, dim, x, R0, R1, R2, P0, P1, T, ROWS)
