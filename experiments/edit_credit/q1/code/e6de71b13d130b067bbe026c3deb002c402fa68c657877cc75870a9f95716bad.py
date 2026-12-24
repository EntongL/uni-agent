import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused GEMM: out = max(0, x @ W^T + b)  where x:(M,K), W:(N,K), b:(N,)
@triton.jit
def _gemm_relu_kernel(Xp, Wp, Bp, Op, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = Xp + (offs_m[:, None] * K + offs_k[None, :])
    w_ptrs = Wp + (offs_n[None, :] * K + offs_k[:, None])

    acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[None, :] & (offs_k[:, None] < K), other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(Bp + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)
    optrs = Op + (offs_m[:, None] * N + offs_n[None, :])
    tl.store(optrs, acc, mask=mask_m[:, None] & mask_n[None, :])


# Two-pass per-row: first compute any(X2>0) over the row, then store (X2>0)&any.
@triton.jit
def _any_and_kernel(X2p, Op, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    any_row = tl.zeros((BM,), dtype=tl.int1)
    for start in range(0, N, BN):
        offs_n = start + tl.arange(0, BN)
        mask = mask_m[:, None] & (offs_n[None, :] < N)
        v = tl.load(X2p + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        pos = v > 0.0
        any_row = tl.maximum(any_row, tl.max(pos.to(tl.int1), 1))

    any_row_b = any_row[:, None]
    for start in range(0, N, BN):
        offs_n = start + tl.arange(0, BN)
        mask = mask_m[:, None] & (offs_n[None, :] < N)
        v = tl.load(X2p + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        pos = v > 0.0
        outv = (pos.to(tl.int8) & any_row_b.to(tl.int8))
        tl.store(Op + offs_m[:, None] * N + offs_n[None, :], outv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N1 = self.fc1.out_features
        N2 = self.fc2.out_features

        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        BM = min(32, triton.next_power_of_2(M))
        h1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, 16))
        _gemm_relu_kernel[grid1](x, w1, b1, h1, M, N1, K,
                                 BM=BM, BN=16, BK=32, num_warps=4)

        h2 = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        grid2 = (triton.cdiv(M, BM), triton.cdiv(N2, 16))
        _gemm_relu_kernel[grid2](h1, w2, b2, h2, M, N2, N1,
                                 BM=BM, BN=16, BK=32, num_warps=4)

        out = torch.empty((M, N2), device=x.device, dtype=torch.int8)
        grid3 = (triton.cdiv(M, BM),)
        _any_and_kernel[grid3](h2, out, M, N2, BM=BM, BN=16, num_warps=4)

        return out.bool()
