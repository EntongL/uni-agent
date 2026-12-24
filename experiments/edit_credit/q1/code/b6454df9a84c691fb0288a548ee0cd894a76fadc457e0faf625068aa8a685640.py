import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, y_ptr,
    C, L, M, N, K,
    K2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BL: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_l = tl.program_id(2)
    pid_b = tl.program_id(3)

    b = pid_b
    m0 = pid_m * BM
    n0 = pid_n * BN
    l0 = pid_l * BL

    m = m0 + tl.arange(0, BM)
    n = n0 + tl.arange(0, BN)
    l = l0 + tl.arange(0, BL)

    acc = tl.zeros((BM, BN, BL), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K):
        # x[b, c, n + k] -> [BK, BL]
        c = tl.arange(0, BK)
        cx = n + k
        xm = (c < K2) & (cx >= 0) & (cx < L)
        x_ptrs = x_ptr + ((b * C + c) * L + cx)[None, :]
        x_tile = tl.load(x_ptrs, mask=xm[None, :], other=0.0)

        # w[o, c, k] -> [BM, BK]
        wm = (m < M) & (c < K2)
        w_ptrs = w_ptr + (m[:, None] * C + c[None, :]) * K + k
        w_tile = tl.load(w_ptrs, mask=wm, other=0.0)

        # acc[m, n, l] += sum_c w[m, c, k] * x[c, n + k]
        acc += w_tile[:, None, :] * x_tile[None, :, :]

    out_ptrs = y_ptr + ((b * M + m[:, None, None]) * N + n[None, :, None]) * L + l[None, None, :]
    om = (m < M)[:, None, None] & (n < N)[None, :, None] & (l < L)[None, None, :]
    tl.store(out_ptrs, acc, mask=om)


def _conv1d_triton(x, weight):
    # x: [B, C, L] contiguous, weight: [M, C, K] contiguous
    B, C, L = x.shape
    M, Cw, K = weight.shape
    assert C == Cw
    N = L  # stride=1, padding=(K-1)//2 -> same width
    K2 = max(1, triton.next_power_of_2(C))
    BK = 64
    BM = 64
    BN = 64
    BL = 64
    out = torch.empty((B, M, N, L), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), triton.cdiv(L, BL), B)
    _conv1d_kernel[grid](
        x, weight, out, C, L, M, N, K,
        K2=K2, BM=BM, BN=BN, BL=BL, BK=BK,
    )
    return out.view(B, M, N * L)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim)
        w1 = self.transpose.weight
        b1 = self.transpose.bias
        y1 = _conv1d_triton(x.contiguous(), w1.contiguous())
        y1 = y1 + b1.view(1, -1, 1)
        w2 = self.conv1d.weight
        b2 = self.conv1d.bias
        y2 = _conv1d_triton(y1.contiguous(), w2.contiguous())
        y2 = y2 + b2.view(1, -1, 1)
        return y2
