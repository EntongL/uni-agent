import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(X, W, B, OUT,
                        M, N, K,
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
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        bt = tl.trans(b)
        acc += tl.sum(a[:, :, None] * bt[None, :, :], axis=1)
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _softmax_hardtanh_kernel(H, OUT,
                             M, N,
                             BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(H + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=-float('inf'))
    m = tl.max(x, axis=1)
    m = tl.where(m == -float('inf'), 0.0, m)
    e = tl.exp(x - m[:, None])
    s = tl.sum(e, axis=1)
    y = e / s[:, None]
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], y, mask=mask)


@triton.jit
def _linear_kernel(X, W, B, OUT,
                   M, N, K,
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
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        bt = tl.trans(b)
        acc += tl.sum(a[:, :, None] * bt[None, :, :], axis=1)
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        H = self.hidden_size
        C = self.num_classes

        h = torch.empty((M, H), device=x.device, dtype=torch.float32)
        grid1 = (triton.cdiv(M, 16), triton.cdiv(H, 64))
        _linear_relu_kernel[grid1](x, self.fc1.weight, self.fc1.bias, h,
                                   M, H, K, BM=16, BN=64, BK=32)

        h2 = torch.empty((M, H), device=x.device, dtype=torch.float32)
        grid2 = (triton.cdiv(M, 16), triton.cdiv(H, 64))
        _softmax_hardtanh_kernel[grid2](h, h2, M, H, BM=16, BN=64)

        out = torch.empty((M, C), device=x.device, dtype=torch.float32)
        grid3 = (triton.cdiv(M, 16), triton.cdiv(C, 16))
        _linear_kernel[grid3](h2, self.fc2.weight, self.fc2.bias, out,
                              M, C, H, BM=16, BN=16, BK=32)

        return out.to(x.dtype)
