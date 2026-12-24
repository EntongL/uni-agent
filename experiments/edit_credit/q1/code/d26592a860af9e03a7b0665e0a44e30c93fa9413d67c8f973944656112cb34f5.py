import os

os.environ.setdefault("TRITON_ALL_BLOCKS_PARALLEL", "1")

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_kernel(
    x_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    y_ptr,
    M,
    N,
    N2,
    K,
    K2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N2: tl.constexpr,
    BLOCK_K2: tl.constexpr,
):
    # Fused two-layer linear in a SINGLE kernel launch:
    #   h[M, N]  = x[M, K] @ W1[N, K].T + b1[N]
    #   y[M, N2] = h[M, N] @ W2[N2, N].T + b2[N2]
    pid = tl.program_id(0)
    num_n2_tiles = tl.cdiv(N2, BLOCK_N2)
    pid_m = pid // num_n2_tiles
    pid_n2 = pid - pid_m * num_n2_tiles

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n2 = pid_n2 * BLOCK_N2 + tl.arange(0, BLOCK_N2)
    offs_k = tl.arange(0, BLOCK_K)
    offs_k2 = tl.arange(0, BLOCK_K2)

    # ---- layer 1: h[m, n] = sum_k x[m, k] * W1[n, k] + b1[n] ----
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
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

        # ---- layer 2 contribution: y[m, n2] += sum_k2 h[m, k2] * W2[n2, k2] ----
        w2_offsets = offs_n2[None, :] * K2 + offs_k2[:, None]
        w2_mask = (offs_n2[None, :] < N2) & (offs_k2[:, None] < K2)
        w2 = tl.load(w2_ptr + w2_offsets, mask=w2_mask, other=0.0)
        acc2 = tl.dot(acc, w2, out_dtype=tl.float32)

        y_offsets = offs_m[:, None] * N2 + offs_n2[None, :]
        y_mask = (offs_m[:, None] < M) & (offs_n2[None, :] < N2)
        if n0 == 0:
            b2 = tl.load(b2_ptr + offs_n2, mask=offs_n2 < N2, other=0.0)
            tl.store(y_ptr + y_offsets, (acc2 + b2[None, :]).to(y_ptr.dtype.element_ty), mask=y_mask)
        else:
            cur = tl.load(y_ptr + y_offsets, mask=y_mask, other=0.0)
            tl.store(y_ptr + y_offsets, (cur + acc2).to(y_ptr.dtype.element_ty), mask=y_mask)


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
        K2 = N

        BM, BN, BK = 16, 32, 64
        BN2, BK2 = 32, 64
        y = torch.empty((M, N2), device=x.device, dtype=out_dtype)
        grid = (triton.cdiv(M, BM) * triton.cdiv(N2, BN2),)
        _fused_linear_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, y,
            M, N, N2, K, K2,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            BLOCK_N2=BN2, BLOCK_K2=BK2,
        )
        return y
