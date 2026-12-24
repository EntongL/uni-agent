import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

__all__ = ["ModelNew"]


def _fmax(a, b):
    return (a + b + tl.math.fabs(a - b)) * 0.5


def _fmin(a, b):
    return (a + b - tl.math.fabs(a - b)) * 0.5


def _rsqrt_f32(z):
    return tl.math.rsqrt(z.to(tl.float32)).to(z.dtype)


@triton.jit
def _rsqrt_kernel(
    X, Y,
    n_elem,
    BLOCK_SIZE,
):
    pid = tl.program_id(0)
    blk = pid * BLOCK_SIZE
    offs = blk + tl.arange(0, BLOCK_SIZE)
    msk = offs < n_elem
    x = tl.load(X + offs, mask=msk)
    y = _rsqrt_f32(tl.abs(x).to(tl.float32) + 1e-5)
    tl.store(Y + offs, y, mask=msk)


@triton.jit
def _avgpool1d_k3s2p1_kernel(
    P, O,
    M, C, L,
    OUT_L,
    BLK_C, BLK_L,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    c = pid_c * BLK_C + tl.arange(0, BLK_C)
    o = pid_o * BLK_L + tl.arange(0, BLK_L)
    mrow = pid_m * C + c
    col = 2 * o

    p0c = tl.load(P + (mrow * L + (col - 1))[:, None] + tl.zeros((BLK_C, 1), P.dtype.element_ty), mask=(col[:, None] - 1 >= 0), other=0.0)
    tl.static_assert(True)
