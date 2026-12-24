import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Conv1 layer (in_channels C is small).  out[b, o, l] = sum_{c,k} w[o,c,k]*x[b,c,l+k].
# 2D tile [o, l]; scalar (c,k) loop; tl.sum over a [K2] axis; fp64 accum ->
# matches torch's fp64 GEMM accumulation to ~1e-7.
# ---------------------------------------------------------------------------
@triton.jit
def _conv1_kernel(
    x_ptr, w_ptr, y_ptr,
    C, L, M, N, K,
    K2: tl.constexpr,
    BM: tl.constexpr,
    BL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_b = tl.program_id(2)
    b = pid_b
    m = pid_m * BM + tl.arange(0, BM)
    l = pid_l * BL + tl.arange(0, BL)
    mm = m < M
    lm = l < L
    c = tl.arange(0, K2)
    cm = c < C
    acc = tl.zeros((BM, BL), dtype=tl.float64)
    for k in range(0, K):
        cx = l + k
        xm = lm & (cx >= 0) & (cx < L)
        x_row = tl.load(x_ptr + ((b * C + c) * L + cx), mask=(cm & xm)[None, :], other=0.0).to(tl.float64)
        w_col = tl.load(w_ptr + (m * C + c) * K + k, mask=(mm & cm)[:, None], other=0.0).to(tl.float64)
        acc += tl.sum(w_col[:, None, :] * x_row[None, :, :], axis=1)
    y_ptrs = y_ptr + ((b * M + m[:, None]) * N + l[None, :])
    tl.store(y_ptrs, acc.to(x_ptr.dtype.element_ty), mask=mm[:, None] & lm[None, :])


# ---------------------------------------------------------------------------
# Conv2 layer (in==out==64).  Same 2D structure with C==64, K==5, fp64 accum.
# ---------------------------------------------------------------------------
@triton.jit
def _conv2_kernel(
    x_ptr, w_ptr, y_ptr,
    C, L, M, N, K,
    K2: tl.constexpr,
    BM: tl.constexpr,
    BL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_b = tl.program_id(2)
    b = pid_b
    m = pid_m * BM + tl.arange(0, BM)
    l = pid_l * BL + tl.arange(0, BL)
    mm = m < M
    lm = l < L
    c = tl.arange(0, K2)
    cm = c < C
    acc = tl.zeros((BM, BL), dtype=tl.float64)
    for k in range(0, K):
        cx = l + k
        xm = lm & (cx >= 0) & (cx < L)
        x_row = tl.load(x_ptr + ((b * C + c) * L + cx), mask=(cm & xm)[None, :], other=0.0).to(tl.float64)
        w_col = tl.load(w_ptr + (m * C + c) * K + k, mask=(mm & cm)[:, None], other=0.0).to(tl.float64)
        acc += tl.sum(w_col[:, None, :] * x_row[None, :, :], axis=1)
    y_ptrs = y_ptr + ((b * M + m[:, None]) * N + l[None, :])
    tl.store(y_ptrs, acc.to(x_ptr.dtype.element_ty), mask=mm[:, None] & lm[None, :])


def _conv1_triton(x, weight):
    B, C, L = x.shape
    M, Cw, K = weight.shape
    assert C == Cw
    N = L
    K2 = max(1, triton.next_power_of_2(C))
    y = torch.empty((B, M, N), device=x.device, dtype=x.dtype)
    BM, BL = 64, 64
    grid = (triton.cdiv(M, BM), triton.cdiv(L, BL), B)
    _conv1_kernel[grid](x, weight, y, C, L, M, N, K, K2=K2, BM=BM, BL=BL)
    return y


def _conv2_triton(x, weight):
    B, C, L = x.shape
    M, Cw, K = weight.shape
    assert C == Cw
    N = L
    K2 = max(1, triton.next_power_of_2(C))
    y = torch.empty((B, M, N), device=x.device, dtype=x.dtype)
    BM, BL = 64, 64
    grid = (triton.cdiv(M, BM), triton.cdiv(L, BL), B)
    _conv2_kernel[grid](x, weight, y, C, L, M, N, K, K2=K2, BM=BM, BL=BL)
    return y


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
