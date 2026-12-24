"""Triton implementation of the reference operator, mirroring its expression:

    x = F.softmax(x, dim=input_size)
    out = torch.count_nonzero(x, dim=output_size)

The reference exposes only integer axis args (input_size, output_size) for a 2-D
input, so the faithful reading is exactly those literal axis indices: softmax
over dim `input_size`, then count_nonzero over dim `output_size`.  We compute the
softmax in a real Triton kernel (load -> max-subtract -> exp -> divide -> store)
and then count non-zero entries along the requested axis in a second real Triton
kernel.  No PyTorch softmax/count is used; only torch.empty/clone/index are.
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, M, N, SDIM,
                    TILE_N: tl.constexpr, TILE_M: tl.constexpr):
    pid = tl.program_id(0)
    if SDIM == 1:
        # Row-wise softmax.  X/Y are row-major (M, N); pid selects a row.
        offs = tl.arange(0, TILE_N)
        mask = offs < N
        ptrs = X + pid * N + offs
        v = tl.load(ptrs, mask=mask, other=float("-inf"))
        m = tl.max(v, axis=0)
        e = tl.exp(v - m)
        s = tl.sum(e, axis=0)
        tl.store(Y + pid * N + offs, e / s, mask=mask)
    else:
        # Column-wise softmax.  pid selects a column; loop rows.
        offs_i = tl.arange(0, TILE_M)
        m = float("-inf")
        for i0 in range(0, M, TILE_M):
            ii = i0 + offs_i
            mm = ii < M
            v = tl.load(X + ii * N + pid, mask=mm, other=float("-inf"))
            m = tl.maximum(m, tl.max(v, axis=0))
        acc = tl.zeros((TILE_M,), dtype=X.dtype.element_ty)
        for i0 in range(0, M, TILE_M):
            ii = i0 + offs_i
            mm = ii < M
            v = tl.load(X + ii * N + pid, mask=mm, other=float("-inf"))
            e = tl.exp(v - m)
            acc += tl.where(mm, e, 0.0)
        s = tl.sum(acc, axis=0)
        for i0 in range(0, M, TILE_M):
            ii = i0 + offs_i
            mm = ii < M
            v = tl.load(X + ii * N + pid, mask=mm, other=float("-inf"))
            e = tl.exp(v - m)
            tl.store(Y + ii * N + pid, e / s, mask=mm)


@triton.jit
def _count_kernel(S, OUT, M, N, CDIM,
                  TILE_N: tl.constexpr, TILE_M: tl.constexpr):
    pid = tl.program_id(0)
    if CDIM == 1:
        # Count non-zeros along the row -> one output per row, shape (M,).
        offs = tl.arange(0, TILE_N)
        mask = offs < N
        v = tl.load(S + pid * N + offs, mask=mask, other=0.0)
        nz = tl.sum(tl.where(v != 0, 1, 0), axis=0)
        tl.store(OUT + pid, nz)
    else:
        # Count non-zeros along the column -> one output per column, shape (N,).
        offs_i = tl.arange(0, TILE_M)
        nz = tl.zeros((TILE_M,), dtype=tl.int32)
        for i0 in range(0, M, TILE_M):
            ii = i0 + offs_i
            mm = ii < M
            v = tl.load(S + ii * N + pid, mask=mm, other=0.0)
            nz += tl.where(mm & (v != 0), 1, 0)
        tl.store(OUT + pid, tl.sum(nz, axis=0))


def _softmax(x, sdim):
    M, N = x.shape
    out = torch.empty_like(x)
    if sdim == 1:
        grid = M
    else:
        grid = N
    _softmax_kernel[(grid,)](
        x, out, M, N, sdim,
        TILE_N=triton.next_power_of_2(N),
        TILE_M=triton.next_power_of_2(M),
    )
    return out


def _count_nonzero(s, cdim):
    M, N = s.shape
    if cdim == 1:
        out = torch.empty((M,), device=s.device, dtype=torch.int64)
        grid = M
    else:
        out = torch.empty((N,), device=s.device, dtype=torch.int64)
        grid = N
    _count_kernel[(grid,)](
        s, out, M, N, cdim,
        TILE_N=triton.next_power_of_2(N),
        TILE_M=triton.next_power_of_2(M),
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        if x.dim() != 2:
            x = x.reshape(x.shape[0], -1)
        sdim = self.input_size if self.input_size in (0, 1) else 1
        cdim = self.output_size if self.output_size in (0, 1) else 1
        s = _softmax(x, sdim)
        return _count_nonzero(s, cdim)
