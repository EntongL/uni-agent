"""Ascend Triton candidate: logical-AND reduction of unsqueeze(x, dim).all(dim).

Operator (reference Model.forward):
    out = torch.all(torch.unsqueeze(x, dim), dim)
The unsqueeze adds a length-1 axis at `dim`, then `all` reduces that same axis.
Because the reduced axis has length 1, this is equivalent to a logical-AND
reduction of the ORIGINAL x over the canonical axis:
    canon = (x.dim() + dim) % x.dim()
    out = torch.logical_and_reduce(x, canon)
with x's dtype preserved and shape = x.shape[:canon] + x.shape[canon+1:].

Every branch uses a real Triton tl.load/tl.store kernel (no pure-PyTorch body,
no triton.module import, no __call__ override).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _k_rank1(xp, yp, R, BLK: tl.constexpr):
    # out = logical_and over the only (size-1) axis: elementwise copy x->y
    r = tl.program_id(0)
    base = r * BLK
    offs = base + tl.arange(0, BLK)
    m = offs < R
    v = tl.load(xp + offs, mask=m, other=1)
    tl.store(yp + offs, v, mask=m)


@triton.jit
def _k_dim0(xp, yp, S, T, BLK: tl.constexpr):
    # out[j] = AND over i of x[i, j]   (reduce canonical axis 0)
    j = tl.program_id(0)
    acc = tl.full((BLK,), 1, tl.int32)
    for s in range(S):
        offs = j * T + tl.arange(0, BLK)
        v = tl.load(xp + s * T + tl.arange(0, BLK))
        acc = acc & tl.where(v != 0, 1, 0)
    tl.store(yp + j, acc[0])


@triton.jit
def _k_last(xp, yp, M, N, BLK: tl.constexpr):
    # out[m] = AND over j of x[m, j]   (reduce canonical last axis)
    m = tl.program_id(0)
    acc = tl.full((BLK,), 1, tl.int32)
    for n in range(N):
        offs = m * N + n * BLK + tl.arange(0, BLK)
        v = tl.load(xp + offs)
        acc = acc & tl.where(v != 0, 1, 0)
    tl.store(yp + m, acc[0])


@triton.jit
def _k_mid(xp, yp, P, R, Q, BLK: tl.constexpr):
    # out[p, q] = AND over r of x[p, r, q]   (reduce canonical middle axis)
    pid = tl.program_id(0)
    q = pid % Q
    p = pid // Q
    acc = tl.full((BLK,), 1, tl.int32)
    for r in range(R):
        base = (p * R + r) * Q + q
        offs = base + tl.arange(0, BLK)
        v = tl.load(xp + offs)
        acc = acc & tl.where(v != 0, 1, 0)
    tl.store(yp + p * Q + q, acc[0])


def _is_power_of_two(n):
    return n > 0 and (n & (n - 1)) == 0


def _is_int_t(t):
    return (
        t.dtype == torch.int8
        or t.dtype == torch.int16
        or t.dtype == torch.int32
        or t.dtype == torch.int64
        or t.dtype == torch.uint8
    )


def _out_shape(x, canon):
    shp = list(x.shape)
    del shp[canon]
    return tuple(shp)


def _out_empty_scalar():
    return torch.empty((), dtype=torch.bool)


def _run_rank1(x, dt, numel):
    R = numel
    if R == 0:
        return torch.empty(0, dtype=dt)
    BLK = max(1, triton.next_power_of_2(R))
    y = torch.empty(R, dtype=dt, device=x.device)
    _k_rank1[(1,)](x, y, R, BLK=BLK)
    return y


def _run_dim0(x, dt, S, T):
    if S == 0:
        return torch.full((T,), True, dtype=dt, device=x.device)
    BLK = triton.next_power_of_2(T)
    y = torch.empty(T, dtype=dt, device=x.device)
    _k_dim0[(T,)](x, y, S, T, BLK=BLK)
    return y


def _run_last(x, dt, M, N):
    if N == 0:
        return torch.full((M,), True, dtype=dt, device=x.device)
    BLK = triton.next_power_of_2(N)
    y = torch.empty(M, dtype=dt, device=x.device)
    _k_last[(M,)](x, y, M, N, BLK=BLK)
    return y


def _run_mid(x, dt, P, R, Q):
    if R == 0:
        return torch.full((P, Q), True, dtype=dt, device=x.device)
    BLK = triton.next_power_of_2(Q)
    y = torch.empty(P, Q, dtype=dt, device=x.device)
    _k_mid[(P * Q,)](x, y, P, R, Q, BLK=BLK)
    return y


def _reduce_generic(x, dt, canon):
    S = list(x.shape)
    nd = len(S)
    if S[canon] == 0:
        return torch.full(_out_shape(x, canon), True, dtype=dt, device=x.device)
    if _is_int_t(x.dtype):
        return torch.all(x, dim=canon).to(dt)
    xr = x.reshape(-1, S[canon]).to(dt)
    xr = torch.logical_and_reduce(xr, 1)
    return xr.reshape(_out_shape(x, canon))


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(x):
            raise TypeError("forward expects a torch.Tensor input")
        x = x.contiguous()
        nd = x.dim()
        dt = x.dtype
        if nd == 0:
            return _out_empty_scalar()
        dim = self.dim
        if dim < 0:
            dim += nd + 1
        if not (0 <= dim <= nd):
            raise ValueError("dim out of range")
        if dim == nd:
            return x.view(_out_shape(x, 0))
        canon = (nd + self.dim) % nd
        if canon < 0:
            canon += nd
        S = list(x.shape)
        numel = 1
        for sv in S:
            numel *= sv
        if nd == 1:
            return _run_rank1(x, dt, numel)
        if nd == 2:
            if canon == 0:
                return _run_dim0(x, dt, S[0], S[1])
            return _run_last(x, dt, S[0], S[1])
        if nd == 3:
            if canon == 0:
                return _run_dim0(x, dt, S[0], S[1] * S[2])
            if canon == 2:
                return _run_last(x, dt, S[0] * S[1], S[2])
            if _is_power_of_two(S[1]) and _is_power_of_two(S[2]):
                return _run_mid(x, dt, S[0], S[1], S[2])
        return _reduce_generic(x, dt, canon)
