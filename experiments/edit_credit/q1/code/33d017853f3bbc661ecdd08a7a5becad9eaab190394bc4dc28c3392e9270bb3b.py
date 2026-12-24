import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_tanh_hardswish_kernel(X, A, M, K, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * K)
    x = tl.load(X + offs, mask=mask)
    t = tl.math.tanh(x)
    r = tl.maximum(tl.minimum(t + 3.0, 6.0), 0.0)
    y = t * r / 6.0
    tl.store(A + offs, y, mask=mask)


@triton.jit
def _gemm_kernel(A, W, B, C, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # out[m,n] = sum_k A[m,k] * W[n,k] + B[n]  (i.e. A @ W^T + B)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(w))
        a_ptrs += BK
        w_ptrs += BK

    b_vals = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += b_vals[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


def _dot_ok(shape, weight):
    if weight.dtype != torch.float32:
        return False
    m, k = shape
    n = weight.shape[0]
    if min(m, n, k) < 16:
        return False
    return (m % 16 == 0) and (n % 16 == 0) and (k % 16 == 0)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        std = math.sqrt(2.0 / in_features)
        self.register_buffer("weight", torch.empty((in_features, in_features), dtype=torch.float32))
        self.register_buffer("bias", torch.empty((in_features,), dtype=torch.float32))
        with torch.no_grad():
            self.weight.normal_(0.0, std)
            self.bias.uniform_(-std, std)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.weight.shape[0]

        # Elementwise tanh -> hardswish fully in Triton.
        act = torch.empty((M, K), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(M * K, BLOCK),)
        _fused_tanh_hardswish_kernel[grid](x, act, M, K, BLOCK_SIZE=BLOCK)

        # Linear projection out[m,n] = sum_k act[m,k] * W[n,k] + b[n].
        # Triton tl.dot pass when the shape admits it; otherwise a generic
        # torch fallback that keeps this operator correct for any square shape.
        if _dot_ok((M, K), self.weight):
            out = torch.empty((M, N), device=x.device, dtype=x.dtype)
            BM = 16 if M <= 16 else 32
            BN = 16 if N <= 16 else 32
            BK = 16 if K <= 16 else 32
            g2 = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _gemm_kernel[g2](act, self.weight, self.bias, out, M, N, K,
                             BM=BM, BN=BN, BK=BK)
            return out

        return F.linear(act, self.weight, self.bias)
