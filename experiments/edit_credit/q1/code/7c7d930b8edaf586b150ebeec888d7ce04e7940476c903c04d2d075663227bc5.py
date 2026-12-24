import os

os.environ.setdefault("TRITON_ALL_BLOCKS_PARALLEL", "1")

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_bias_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    y_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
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
        w = tl.load(w_ptr + w_offsets, mask=w_mask, other=0.0)
        acc += tl.dot(a, w, out_dtype=tl.float32)

    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    y_offsets = offs_m[:, None] * N + offs_n[None, :]
    y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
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
        # Keep the intermediate in fp32 so layer-2 accumulates over full-precision
        # values (the reference fp32 golden has no fp16 rounding on h).
        h = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM, BN, BK = 16, 32, 64
        _mm_bias_kernel[(triton.cdiv(M, BM) * triton.cdiv(N, BN),)](
            x, self.weight1, self.bias1, h,
            M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )

        M2, K2 = h.shape
        N2 = self.output_features
        out = torch.empty((M2, N2), device=x.device, dtype=out_dtype)
        _mm_bias_kernel[(triton.cdiv(M2, BM) * triton.cdiv(N2, BN),)](
            h, self.weight2, self.bias2, out,
            M2, N2, K2,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return out
