import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_relu_kernel(x_ptr, w1_ptr, b1_ptr, out_ptr,
                     M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w1_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        w = tl.load(w_ptrs, mask=(offs_n[:, None] < N), other=0.0)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b1_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _softmax_hardtanh_kernel(x_ptr, out_ptr,
                             M, N,
                             BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)

    x_ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptrs, mask=mask, other=float('-inf'))

    row_max = tl.max(x, axis=1)
    x = x - row_max[:, None]
    e = tl.exp(x)
    denom = tl.sum(e, axis=1)
    s = e / denom[:, None]
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, s, mask=mask)


@triton.jit
def _fc2_kernel(x_ptr, w2_ptr, b2_ptr, out_ptr,
                M, N, K,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w2_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        w = tl.load(w_ptrs, mask=(offs_n[:, None] < N), other=0.0)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b2_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size
        C = self.num_classes

        x = x.contiguous()
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        h = torch.empty((M, N), device=x.device, dtype=x.dtype)
        grid1 = (triton.cdiv(M, 16), triton.cdiv(N, 64))
        _fc1_relu_kernel[grid1](x, w1, b1, h, M, N, K,
                                BM=16, BN=64, BK=64)

        s = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BN = triton.next_power_of_2(N)
        grid_s = (triton.cdiv(M, 16),)
        _softmax_hardtanh_kernel[grid_s](h, s, M, N, BM=16, BN=BN)

        out = torch.empty((M, C), device=x.device, dtype=x.dtype)
        BM2 = 16
        BN2 = triton.next_power_of_2(C)
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(C, BN2))
        _fc2_kernel[grid2](s, w2, b2, out, M, C, N,
                           BM=BM2, BN=BN2, BK=64)

        return out
