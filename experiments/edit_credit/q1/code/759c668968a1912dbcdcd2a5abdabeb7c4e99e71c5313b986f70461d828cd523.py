import torch
import triton
import triton.language as tl


@triton.jit
def _kprod(p, T: tl.constexpr):
    # p is [ROWS, T]; fold the K (axis 1) dimension into [ROWS] via exact product.
    s = T
    while s > 1:
        h = s // 2
        p = tl.join(p[:, 0:h], p[:, h:2 * h]).permute(0, 2, 1).reshape(p.shape[0], h)
        s = h
    return tl.sum(p, 1)


@triton.jit
def _dim2_tril(X, Out, R0, R1, K, RROWS, T, ROWS: tl.constexpr):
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
    p = _kprod(v, T)
    outrow = r0 + tl.arange(0, ROWS)
    omask = outrow < R0
    for c in tl.static_range(0, T):
        colmask = omask & (outrow >= c)
        tl.store(Out + outrow * R1 + c, tl.where(colmask, p, 0.0), mask=colmask)


@triton.jit
def _dim1_tril(X, Out, R0, R1, R2, RROWS, T, ROWS: tl.constexpr):
    b0 = tl.program_id(0)
    r0 = b0 * ROWS
    rk = tl.arange(0, ROWS)
    rk2 = r0 + rk
    rowmask = rk2 < R0
    rkcol = tl.max(tl.where(rowmask, rk2, -1), 0)
    rkeven = rkcol * R1
    rksrc = 0
    ks = tl.arange(0, T)
    mask = (ks[None, :] < R1) & rowmask[:, None]
    ptrs = X + (rkeven[:, None] + ks[None, :] * R2) + rksrc
    v = tl.load(ptrs, mask=mask, other=1.0)
    p = _kprod(v, T)
    outrow = r0 + tl.arange(0, ROWS)
    omask = outrow < R0
    for c in tl.static_range(0, T):
        colmask = omask & (outrow >= c)
        tl.store(Out + outrow * R2 + c, tl.where(colmask, p, 0.0), mask=colmask)


@triton.jit
def _dim0_tril(X, Out, R0, R1, R2, RROWS, T, ROWS: tl.constexpr):
    b0 = tl.program_id(0)
    r0 = b0 * ROWS
    rk = tl.arange(0, ROWS)
    rk2 = r0 + rk
    rowmask = rk2 < R1
    rkcol = tl.max(tl.where(rowmask, rk2, -1), 0)
    rkeven = 0
    rksrc = rkcol * R2
    ks = tl.arange(0, T)
    mask = (ks[None, :] < R0) & rowmask[:, None]
    ptrs = X + (ks[None, :] * R1 + rkeven) * R2 + rksrc[:, None]
    v = tl.load(ptrs, mask=mask, other=1.0)
    p = _kprod(v, T)
    outrow = r0 + tl.arange(0, ROWS)
    omask = outrow < R1
    for c in tl.static_range(0, T):
        colmask = omask & (outrow >= c)
        tl.store(Out + outrow * R2 + c, tl.where(colmask, p, 0.0), mask=colmask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _p2ge(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _next_pow2_ge(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _max_pow2_le(x, y):
    p = 1
    while p <= x and p <= y:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        x = x.contiguous()
        R0, R1, R2 = x.shape[0], x.shape[1], x.shape[2]

        if dim == 0:
            P0, P1, K, T, ROWS, RROWS = R1, R2, R0, _next_pow2(R0), _max_pow2_le(R0, R1), R1
        elif dim == 1:
            P0, P1, K, T, ROWS, RROWS = R0, R2, R1, _next_pow2(R1), _max_pow2_le(R1, R0), R0
        else:
            P0, P1, K, T, ROWS, RROWS = R0, R1, R2, _next_pow2(R2), _max_pow2_le(R2, R1), R0

        out = torch.empty((P0, P1), dtype=x.dtype, device=x.device)
        D0 = P1

        if dim == 2:
            _dim2_tril[(triton.cdiv(R0, ROWS),)](x, out, R0, R1, K, RROWS, T, ROWS=ROWS)
        elif dim == 1:
            _dim1_tril[(triton.cdiv(R0, ROWS),)](x, out, R0, R1, R2, RROWS, T, ROWS=ROWS)
        else:
            _dim0_tril[(triton.cdiv(R1, ROWS),)](x, out, R0, R1, R2, RROWS, T, ROWS=ROWS)
        return out
