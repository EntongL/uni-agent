import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, Y, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
        b = tl.load(w_ptrs, mask=offs_n[None, :] < N, other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    acc = tl.where(offs_m[:, None] < M, acc, 0.0)
    bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _silu_expm1_kernel(Y, X, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    y = tl.load(Y + offs, mask=mask).to(tl.float32)
    # silu: y * sigmoid(y) = y / (1 + exp(-y))
    e = tl.exp(-y)
    silu = y / (1.0 + e)
    # expm1: exp(x) - 1
    res = tl.exp(silu) - 1.0
    tl.store(X + offs, res.to(X.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        w = torch.randn(in_features, in_features) * (in_features ** -0.5)
        b = torch.zeros(in_features)
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 16, 16, 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_kernel[grid](x, self.weight, self.bias, y, M, N, K, BM=BM, BN=BN, BK=BK)

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        total = M * N
        BLOCK_SIZE = 128
        grid2 = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_expm1_kernel[grid2](y, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
