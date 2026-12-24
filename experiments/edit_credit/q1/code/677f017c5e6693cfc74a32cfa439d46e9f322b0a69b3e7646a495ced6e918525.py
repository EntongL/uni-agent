import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_relu(
    X, Y, B, O,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # out[m, n] = relu( sum_k X[m,k]*Y[n,k] + B[n] )
    # X: [M,K] row-major contiguous ; Y: [N,K] row-major contiguous (= nn.Linear weight)
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = Y + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        mask_k = offs_k < K
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)
    c_ptrs = O + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _gemm2_relu_rowand(
    X, Y, B, O, ANY,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # out[m,n] = relu( sum_k X[m,k]*Y[n,k] + B[n] ) ; ANY[m] |= (out[m,:]>0)
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = Y + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        mask_k = offs_k < K
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)

    c_ptrs = O + offs_m[:, None] * N + offs_n[None, :]
    c_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(c_ptrs, acc, mask=c_mask)

    # row logical-or of (acc > 0) over the valid columns of this n-tile
    pos = (acc > 0.0) & mask_n[None, :]
    row_any = tl.max(tl.where(pos, 1, 0), axis=1)
    tl.atomic_max(ANY + offs_m, row_any, mask=mask_m)


def _tile_cfg(M, N, K):
    BM = 128 if M >= 128 else (64 if M >= 64 else 32)
    BN = 128 if N >= 128 else (64 if N >= 64 else 32)
    BK = 32
    GROUP_M = 8
    return BM, BN, BK, GROUP_M


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.fc2.out_features  # hidden_size

        w1 = self.fc1.weight  # [N, K] contiguous (row-major over k)
        w2 = self.fc2.weight  # [N, N] contiguous
        b1 = self.fc1.bias    # [N]
        b2 = self.fc2.bias    # [N]

        BM, BN, BK, GROUP_M = _tile_cfg(M, N, K)

        h = torch.empty((M, N), device=x.device, dtype=x.dtype)
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _gemm_relu[grid1](x, w1, b1, h, M, N, K,
                          BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M)

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        any_row = torch.zeros((M,), device=x.device, dtype=torch.int32)
        grid2 = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _gemm2_relu_rowand[grid2](h, w2, b2, y, any_row, M, N, N,
                                  BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M)

        # final logical_and(any[:,None], y>0)  -> bool [M,N]
        any_b = any_row != 0  # [M]
        out = (y > 0) & any_b[:, None]
        return out
