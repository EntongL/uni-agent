import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(X, W, B, OUT, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += b[None, :]
    acc = tl.maximum(acc, 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _softmax_hardtanh_kernel(H, OUT, N,
                             BN: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BN)
    mask = offs < N
    x = tl.load(H + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.maximum(x, 0.0)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    p = tl.minimum(p, 1.0)
    p = tl.maximum(p, -1.0)
    tl.store(OUT + row * N + offs, p, mask=mask)


@triton.jit
def _gemm_kernel(P, W, B, OUT, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    p_ptrs = P + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        p = tl.load(p_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(p, w, acc)
        p_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += b[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.hidden_size
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        h = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        BK = 16
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _gemm_relu_kernel[grid1](x, w1, b1, h, M, N, K,
                                 BM=BM, BN=BN, BK=BK)

        p = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BN2 = 1024
        grid2 = (M,)
        _softmax_hardtanh_kernel[grid2](h, p, N, BN=BN2)

        C = self.num_classes
        out = torch.empty((M, C), device=x.device, dtype=x.dtype)
        BM2 = 16
        BN3 = 16
        BK3 = 16
        grid3 = (triton.cdiv(M, BM2) * triton.cdiv(C, BN3),)
        _gemm_kernel[grid3](p, w2, b2, out, M, C, N,
                            BM=BM2, BN=BN3, BK=BK3)
        return out
