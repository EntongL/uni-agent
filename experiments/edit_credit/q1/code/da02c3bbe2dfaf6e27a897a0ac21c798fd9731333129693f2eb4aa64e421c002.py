import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardswish_kernel(X_ptr, H_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # tanh
    t = (tl.exp(2.0 * x) - 1.0) / (tl.exp(2.0 * x) + 1.0)
    # hardswish: x * relu6(x+3)/6
    r = tl.maximum(tl.minimum(t + 3.0, 6.0), 0.0)
    y = t * r / 6.0
    tl.store(H_ptr + offs, y.to(H_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _matmul_bias_kernel(H_ptr, W_ptr, B_ptr, C_ptr, M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(H_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]
    c = acc.to(C_ptr.dtype.element_ty)
    tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], c,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.in_features
        W = self.linear.weight
        B = self.linear.bias

        h = torch.empty((M, K), dtype=x.dtype, device=x.device)
        total = M * K
        BLOCK = 128
        _tanh_hardswish_kernel[(triton.cdiv(total, BLOCK),)](x, h, total, BLOCK_SIZE=BLOCK)

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, 16), triton.cdiv(N, 16))
        _matmul_bias_kernel[grid](h, W, B, out, M, N, K, BM=16, BN=16, BK=16)
        return out
