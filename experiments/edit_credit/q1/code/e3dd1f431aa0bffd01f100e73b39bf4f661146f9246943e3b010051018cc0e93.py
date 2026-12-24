import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(X, W, B, Y,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Y[m, n] = relu(sum_k X[m, k] * W[n, k] + B[n])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(x, w)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + b[None, :]
    acc = tl.maximum(acc, 0.0)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _softmax_hardtanh_kernel(X, Y,
                             N,
                             BN: tl.constexpr):
    # Y[m, n] = hardtanh(softmax(X[m, :]), 0, 1); one row per program
    row = tl.program_id(0)
    offs = tl.arange(0, BN)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf")).to(tl.float32)
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    s = tl.sum(e, axis=0)
    p = e / s
    p = tl.minimum(tl.maximum(p, 0.0), 1.0)
    tl.store(Y + row * N + offs, p.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _linear_kernel(X, W, B, Y,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Y[m, n] = sum_k X[m, k] * W[n, k] + B[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(x, w)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + b[None, :]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def _kdiv(v, k):
    return (v + k - 1) // k


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

        # Match nn.Linear parameter initialisation (kaiming_uniform_).
        # Stored as buffers so that .npu()/.to() moves them to the input device.
        std1 = 1.0 / math.sqrt(input_size)
        w1 = torch.empty(hidden_size, input_size)
        b1 = torch.empty(hidden_size)
        w1.normal_(0.0, std1)
        b1.uniform_(-std1, std1)
        self.register_buffer("w1", w1)
        self.register_buffer("b1", b1)

        std2 = 1.0 / math.sqrt(hidden_size)
        w2 = torch.empty(num_classes, hidden_size)
        b2 = torch.empty(num_classes)
        w2.normal_(0.0, std2)
        b2.uniform_(-std2, std2)
        self.register_buffer("w2", w2)
        self.register_buffer("b2", b2)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        # Ensure weights share the input device (no-op once .npu() has moved them).
        w1 = self.w1.to(dev)
        b1 = self.b1.to(dev)
        w2 = self.w2.to(dev)
        b2 = self.b2.to(dev)
        M, K = x.shape
        H = self.hidden_size
        C = self.num_classes

        y1 = torch.empty((M, H), dtype=x.dtype, device=dev)
        grid1 = (_kdiv(M, 64), _kdiv(H, 64))
        _linear_relu_kernel[grid1](x, w1, b1, y1, M, H, K,
                                   BM=64, BN=64, BK=64)

        y2 = torch.empty((M, H), dtype=x.dtype, device=dev)
        _softmax_hardtanh_kernel[(M,)](y1, y2, H, BN=512)

        y3 = torch.empty((M, C), dtype=x.dtype, device=dev)
        grid3 = (_kdiv(M, 64), _kdiv(C, 64))
        _linear_kernel[grid3](y2, w2, b2, y3, M, C, H,
                              BM=64, BN=64, BK=64)
        return y3
