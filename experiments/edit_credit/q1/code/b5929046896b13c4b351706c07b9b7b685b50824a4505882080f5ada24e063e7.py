import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm1_kernel(X, W1, B1, H,
                  M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w1_ptrs = W1 + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w1_ptrs)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BK
        w1_ptrs += BK

    b1 = tl.load(B1 + offs_n)
    h = acc + b1[None, :]

    h_ptrs = H + offs_m[:, None] * N + offs_n[None, :]
    tl.store(h_ptrs, h)


@triton.jit
def _layer2_kernel(H, W2, B2, OUT,
                   M, N,
                   BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)

    h_ptrs = H + offs_m[:, None] * N + offs_n[None, :]
    h = tl.load(h_ptrs)
    e = tl.exp(-2.0 * h)
    h = (1.0 - e) / (1.0 + e) * 0.5

    w2 = tl.load(W2 + offs_n)
    b2 = tl.load(B2)
    out_val = tl.sum(h * w2[None, :], axis=1) + b2

    out_ptrs = OUT + offs_m
    tl.store(out_ptrs, out_val)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.hidden_size
        W1 = self.input_layer.weight
        B1 = self.input_layer.bias
        W2 = self.output_layer.weight
        B2 = self.output_layer.bias

        H = torch.empty((M, N), device=x.device, dtype=x.dtype)
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)

        BM = _next_pow2(max(1, min(16, M)))
        BN = _next_pow2(max(1, min(16, N)))
        BK = _next_pow2(max(1, min(16, K)))

        grid1 = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm1_kernel[grid1](x, W1, B1, H, M, N, K,
                             BM=BM, BN=BN, BK=BK)

        BN2 = _next_pow2(N)
        BM2 = _next_pow2(max(1, min(16, M)))
        grid2 = (triton.cdiv(M, BM2),)
        _layer2_kernel[grid2](H, W2, B2, out, M, N,
                              BM=BM2, BN=BN2)
        return out
