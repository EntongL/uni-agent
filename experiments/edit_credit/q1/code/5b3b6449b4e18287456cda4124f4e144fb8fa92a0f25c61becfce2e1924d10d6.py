import os

os.environ.setdefault("TRITON_ALL_BLOCKS_PARALLEL", "1")

import torch
import torch_npu
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer1_kernel(
    x_ptr,
    w1_ptr,
    b1_ptr,
    h_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # h[M, N] = x[M, K] @ W1[N, K].T + b1[N]
    pid = tl.program_id(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n_tiles
    pid_n = pid - pid_m * num_n_tiles

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kidx = k0 + offs_k
        a_offsets = offs_m[:, None] * K + kidx[None, :]
        w_offsets = offs_n[None, :] * K + kidx[:, None]
        a_mask = (offs_m[:, None] < M) & (kidx[None, :] < K)
        w_mask = (offs_n[None, :] < N) & (kidx[:, None] < K)
        a = tl.load(x_ptr + a_offsets, mask=a_mask, other=0.0)
        w = tl.load(w1_ptr + w_offsets, mask=w_mask, other=0.0)
        acc += tl.dot(a, w, out_dtype=tl.float32)

    bias = tl.load(b1_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    h_offsets = offs_m[:, None] * N + offs_n[None, :]
    h_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(h_ptr + h_offsets, acc.to(h_ptr.dtype.element_ty), mask=h_mask)


@triton.jit
def _layer2_kernel(
    h_ptr,
    w2_ptr,
    b2_ptr,
    y_ptr,
    M,
    N,
    N2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # y[M, N2] = h[M, N] @ W2[N2, N].T + b2[N2]
    pid = tl.program_id(0)
    num_n2_tiles = tl.cdiv(N2, BLOCK_N)
    pid_m = pid // num_n2_tiles
    pid_n2 = pid - pid_m * num_n2_tiles

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n2 = pid_n2 * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, N, BLOCK_K):
        kidx = k0 + offs_k
        a_offsets = offs_m[:, None] * N + kidx[None, :]
        w_offsets = offs_n2[None, :] * N + kidx[:, None]
        a_mask = (offs_m[:, None] < M) & (kidx[None, :] < N)
        w_mask = (offs_n2[None, :] < N2) & (kidx[:, None] < N)
        a = tl.load(h_ptr + a_offsets, mask=a_mask, other=0.0)
        w = tl.load(w2_ptr + w_offsets, mask=w_mask, other=0.0)
        acc += tl.dot(a, w, out_dtype=tl.float32)

    bias = tl.load(b2_ptr + offs_n2, mask=offs_n2 < N2, other=0.0)
    acc = acc + bias[None, :]

    y_offsets = offs_m[:, None] * N2 + offs_n2[None, :]
    y_mask = (offs_m[:, None] < M) & (offs_n2[None, :] < N2)
    tl.store(y_ptr + y_offsets, acc.to(y_ptr.dtype.element_ty), mask=y_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        x = x.contiguous()
        out_dtype = x.dtype
        M, K = x.shape
        N = self.hidden_features
        N2 = self.output_features

        BM, BN, BK = 16, 64, 64

        h = torch.empty((M, N), device=x.device, dtype=out_dtype)
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _layer1_kernel[grid1](
            x, self.weight1, self.bias1, h,
            M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )

        y = torch.empty((M, N2), device=x.device, dtype=out_dtype)
        grid2 = (triton.cdiv(M, BM) * triton.cdiv(N2, BN),)
        _layer2_kernel[grid2](
            h, self.weight2, self.bias2, y,
            M, N, N2,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return y
