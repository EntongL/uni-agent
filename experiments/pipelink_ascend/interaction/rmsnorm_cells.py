"""Residual RMSNorm cells.

e=0 is one program per row: a block loop accumulates the sum of squares, then a
second loop writes the normalized row. That launch is kernels/rmsnorm_b2.py.
e=1 is two kernels. The first writes an FP32 partial sum for every row and
block into a buffer of shape M x ceil(N/BLOCK). Tail elements are masked to
zero. The second kernel sums those partials, normalizes, and stores FP16.
"""

from __future__ import annotations

import triton
import triton.language as tl

from kernels.rmsnorm_b2 import launch as launch_single


@triton.jit
def partial_sq_kernel(x_ptr, res_ptr, partial_ptr, N, nblocks, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // nblocks
    blk = pid % nblocks
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0).to(tl.float32)
    residual = tl.load(res_ptr + row * N + offs, mask=mask, other=0).to(tl.float32)
    u = x + residual
    tl.store(partial_ptr + row * nblocks + blk, tl.sum(u * u, axis=0))


@triton.jit
def merge_norm_kernel(x_ptr, res_ptr, w_ptr, partial_ptr, y_ptr, N, eps, nblocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = 0.0
    for blk in range(nblocks):
        acc += tl.load(partial_ptr + row * nblocks + blk)
    mean = acc / N
    r = tl.rsqrt(mean + eps)
    for blk in range(nblocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + row * N + offs, mask=mask, other=0).to(tl.float32)
        residual = tl.load(res_ptr + row * N + offs, mask=mask, other=0).to(tl.float32)
        u = x + residual
        w = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32)
        tl.store(y_ptr + row * N + offs, (u * r * w).to(tl.float16), mask=mask)


@triton.jit
def no_norm_kernel(x_ptr, res_ptr, w_ptr, y_ptr, N, num_blocks, BLOCK: tl.constexpr):
    """Detector: same residual add and weight, normalization removed."""
    row = tl.program_id(0)
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + row * N + offs, mask=mask, other=0).to(tl.float32)
        residual = tl.load(res_ptr + row * N + offs, mask=mask, other=0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32)
        u = x + residual
        tl.store(y_ptr + row * N + offs, (u * w).to(tl.float16), mask=mask)


def launch_e0(x, residual, weight, y, eps: float, block: int) -> None:
    launch_single(x, residual, weight, y, eps, block)


def launch_e1(x, residual, weight, y, partial, eps: float, block: int) -> None:
    m, n = x.shape
    nblocks = triton.cdiv(n, block)
    partial_sq_kernel[(m * nblocks,)](x, residual, partial, n, nblocks, BLOCK=block)
    merge_norm_kernel[(m,)](x, residual, weight, partial, y, n, eps, nblocks, BLOCK=block)


def launch_no_norm(x, residual, weight, y, block: int) -> None:
    m, n = x.shape
    no_norm_kernel[(m,)](x, residual, weight, y, n, triton.cdiv(n, block), BLOCK=block)
