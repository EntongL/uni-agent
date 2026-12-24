import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_softplus_div_kernel(
    A, B, Bias, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(Bias + offs_n)
    acc = acc + bias[None, :]

    # softplus(acc) / 2.0
    sp = tl.log(1.0 + tl.exp(-tl.abs(acc))) + tl.maximum(acc, 0.0)
    sp = sp * 0.5

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, sp.to(C.dtype.element_ty))


@triton.jit
def _gemm_bias_kernel(
    A, B, Bias, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(Bias + offs_n)
    acc = acc + bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        N2 = self.output_size

        w1 = self.fc1.weight  # (N1, K1)
        b1 = self.fc1.bias    # (N1,)
        w2 = self.fc2.weight  # (N2, N1)
        b2 = self.fc2.bias    # (N2,)

        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK = 32

        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _gemm_softplus_div_kernel[grid1](x, w1, b1, h, M, N1, K1, BM=BM, BN=BN, BK=BK)

        grid2 = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _gemm_bias_kernel[grid2](h, w2, b2, out, M, N2, N1, BM=BM, BN=BN, BK=BK)

        return out
