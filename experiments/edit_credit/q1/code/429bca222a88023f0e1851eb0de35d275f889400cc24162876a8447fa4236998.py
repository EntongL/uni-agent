import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_max_softplus(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            x_t = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
            w_t = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        else:
            k_mask = (offs_k[None, :] < K)
            x_t = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask, other=0.0)
            w_t = tl.load(w_ptrs, mask=mask_n[:, None] & k_mask, other=0.0)
        # w is (N, K) for out = x @ W^T ; acc[m,n] += sum_k x[m,k]*w[n,k]
        acc += tl.dot(x_t, tl.trans(w_t))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    # bias
    b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += b[None, :]

    # y = acc ; z = max(y, 0) ; out = softplus(z) = log(1 + exp(z))
    y = acc
    z = tl.maximum(y, 0.0)
    # stable softplus: log(1+exp(z)) ; z>=0 here so exp safe-ish, use stable form
    out = tl.math.log1p(tl.math.exp(z))

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = 512
        w = torch.empty((self.out_features, in_features), dtype=torch.float32)
        b = torch.empty((self.out_features,), dtype=torch.float32)
        nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(b, -bound, bound)
        self.register_parameter("linear1_weight", nn.Parameter(w))
        self.register_parameter("linear1_bias", nn.Parameter(b))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        EVEN_K = (K % BLOCK_K) == 0
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_linear_max_softplus[grid](
            x,
            self.linear1_weight,
            self.linear1_bias,
            out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            EVEN_K=EVEN_K,
        )
        return out
