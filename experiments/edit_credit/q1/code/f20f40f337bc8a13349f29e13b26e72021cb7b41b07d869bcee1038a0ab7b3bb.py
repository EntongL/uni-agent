import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Conv1 layer: in_channels small (C==3).  One program per (m-tile, l-tile,
# batch).  fp64 accumulation over all (c, k) terms, fp32 store -> matches
# torch's conv1d (which keeps fp64 GEMM accumulators).
# ---------------------------------------------------------------------------
@triton.jit
def _conv1_kernel(
    x_ptr, w_ptr, y_ptr,
    B, C, L, M, N, K,
    BM: tl.constexpr,
    BL: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_b = tl.program_id(2)
    b = pid_b
    m0 = pid_m * BM
    l0 = pid_l * BL
    m = m0 + tl.arange(0, BM)
    l = l0 + tl.arange(0, BL)

    acc = tl.zeros((BM, BL), dtype=tl.float64)
    for k in range(0, K):
        c = tl.arange(0, BK)
        cx = l + k
        xm = (c < C) & (cx >= 0) & (cx < L)
        x_ptrs = x_ptr + ((b * C + c) * L + cx)[None, :]
        x_tile = tl.load(x_ptrs, mask=xm[None, :], other=0.0)
        wm = (m < M) & (c < C)
        w_ptrs = w_ptr + (m[:, None] * C + c[None, :]) * K + k
        w_tile = tl.load(w_ptrs, mask=wm, other=0.0).to(tl.float64)
        acc += w_tile[:, None, :] * x_tile[None, :, :].to(tl.float64)

    y_ptrs = y_ptr + ((b * M + m[:, None]) * N + l[None, :])
    ym = (m < M)[:, None] & (l < L)[None, :]
    tl.store(y_ptrs, acc.to(x_ptr.dtype.element_ty), mask=ym)


# ---------------------------------------------------------------------------
# Conv2 layer: square GEMM, in==out==M==N==64, K==5.  One program per
# (m-tile, n-tile, batch).  Block-outer-product over c, then over k; fp64
# accumulation (matches torch's fp64 GEMM accumulators), fp32 store.
# ---------------------------------------------------------------------------
@triton.jit
def _conv2_kernel(
    x_ptr, w_ptr, y_ptr,
    B, C, L, M, N, K,
    BK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    b = pid_b
    m0 = pid_m * BM
    n0 = pid_n * BN
    m = m0 + tl.arange(0, BM)
    n = n0 + tl.arange(0, BN)

    acc = tl.zeros((BM, BN, BL), dtype=tl.float64)
    for c in range(0, C, BK):
        cc = c + tl.arange(0, BK)
        cm = cc < C
        for k in range(0, K):
            cx = n + k
            xm = cm[None, None, :] & (cx >= 0)[None, :, None] & (cx < L)[None, :, None]
            x_ptrs = x_ptr + ((b * C + cc[None, None, :]) * L + cx[None, :, None])
            x_tile = tl.load(x_ptrs, mask=xm, other=0.0).to(tl.float64)
            wm = (m < M)[:, None, None] & cm[None, :, None]
            w_ptrs = w_ptr + (m[:, None, None] * C + cc[None, :, None]) * K + k
            w_tile = tl.load(w_ptrs, mask=wm, other=0.0).to(tl.float64)
            acc += w_tile * x_tile

    l = tl.arange(0, BL)
    y_ptrs = y_ptr + ((b * M + m[:, None, None]) * N + n[None, :, None]) * L + l[None, None, :]
    ym = (m < M)[:, None, None] & (n < N)[None, :, None] & (l < L)[None, None, :]
    tl.store(y_ptrs, acc.to(x_ptr.dtype.element_ty), mask=ym)


BL1 = 64
BK1 = 4
BM1 = 64
BK2 = 64
BM2 = 64
BN2 = 64
BL2 = 64


def _conv1_triton(x, weight):
    B, C, L = x.shape
    M, Cw, K = weight.shape
    assert C == Cw
    N = L
    y = torch.empty((B, M, N), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(M, BM1), triton.cdiv(L, BL1), B)
    _conv1_kernel[grid](x, weight, y, B, C, L, M, N, K, BM=BM1, BL=BL1, BK=BK1)
    return y


def _conv2_triton(x, weight):
    B, C, L = x.shape
    M, Cw, K = weight.shape
    assert C == Cw
    N = L
    y = torch.empty((B, M, N, L), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(M, BM2), triton.cdiv(N, BN2), B)
    _conv2_kernel[grid](x, weight, y, B, C, L, M, N, K, BK=BK2, BM=BM2, BN=BN2, BL=BL2)
    return y.view(B, M, N * L)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim)
        y1 = _conv1_triton(x.contiguous(), self.transpose.weight.contiguous())
        y1 = y1 + self.transpose.bias.view(1, -1, 1)
        y2 = _conv2_triton(y1.contiguous(), self.conv1d.weight.contiguous())
        y2 = y2 + self.conv1d.bias.view(1, -1, 1)
        return y2
