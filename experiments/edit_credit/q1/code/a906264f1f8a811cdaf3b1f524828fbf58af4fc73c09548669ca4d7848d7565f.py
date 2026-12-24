import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(A, B, C, bias,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Compute C = A @ B.T + bias where A is (M,K), B is (N,K), bias is (N,)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK

    bias_vals = tl.load(bias + offs_n)
    acc += bias_vals[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


@triton.jit
def _softplus_div_kernel(X, Y, total_elements, BLOCK_SIZE: tl.constexpr):
    """Y = softplus(X) / 2.0, elementwise"""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    x = tl.load(X + offs, mask=mask)
    # softplus(x) = log(1 + exp(x)), use stable form: max(x,0) + log1p(exp(-|x|))
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    y = sp / 2.0
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _gemm_kernel_nobias(A, B, C,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Compute C = A @ B.T where A is (M,K), B is (N,K)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        M, K1 = x.shape
        N1 = self.hidden_size
        N2 = self.output_size
        K2 = self.hidden_size

        x = x.contiguous()
        w1 = self.fc1.weight  # (N1, K1)
        b1 = self.fc1.bias    # (N1,)
        w2 = self.fc2.weight  # (N2, K2)
        b2 = self.fc2.bias    # (N2,)

        # GEMM1: h1 = x @ w1.T + b1, shape (M, N1)
        h1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BM, BN, BK = 64, 64, 32
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _gemm_kernel[grid1](x, w1, h1, b1, M, N1, K1, BM=BM, BN=BN, BK=BK)

        # Elementwise: h2 = softplus(h1) / 2.0
        h2 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        total = M * N1
        BLOCK_SIZE = 1024
        grid_e = (triton.cdiv(total, BLOCK_SIZE),)
        _softplus_div_kernel[grid_e](h1, h2, total, BLOCK_SIZE=BLOCK_SIZE)

        # GEMM2: out = h2 @ w2.T + b2, shape (M, N2)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM2, BN2, BK2 = 64, 64, 32
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_kernel[grid2](h2, w2, out, b2, M, N2, K2, BM=BM2, BN=BN2, BK=BK2)

        return out
