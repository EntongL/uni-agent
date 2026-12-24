import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_kernel(A, Out, num, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num
    a = tl.load(A + offs, mask=mask)
    tl.store(Out + offs, tl.exp(a) - 1.0, mask=mask)


@triton.jit
def _bmm_kernel(A, B, Bias, C, Out,
                M, N, K,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    a_ptr = A + (pid_b * M) * K
    b_ptr = B + (pid_b * K) * N
    bias_ptr = Bias + (pid_b * M) * N
    c_ptr = C + (pid_b * M) * N
    out_ptr = Out + (pid_b * M) * N

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(a, b, acc)

    bias = tl.load(bias_ptr + offs_m[:, None] * N + offs_n[None, :])
    d = bias + acc
    c = tl.load(c_ptr + offs_m[:, None] * N + offs_n[None, :])
    e = d * c
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], e)


class ModelNew(nn.Module):
    def __init__(self, batch_size, m, n, k, in_dim, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.batch_size = batch_size
        self.m = m
        self.n = n
        self.k = k
        self.in_dim = in_dim

    def forward(self, A, B, C):
        batch_size, m, k = A.shape
        n = B.shape[2]
        E = torch.empty((batch_size, m, n), dtype=A.dtype, device=A.device)
        Aexp = torch.empty_like(A)

        num = A.numel()
        block = 1024
        grid_exp = (triton.cdiv(num, block),)
        _expm1_kernel[grid_exp](A, Aexp, num, BLOCK=block)

        BM, BN, BK = 64, 64, 64
        grid = (batch_size, triton.cdiv(m, BM), triton.cdiv(n, BN))
        _bmm_kernel[grid](Aexp, B, self.bias, C, E, m, n, k,
                          BM=BM, BN=BN, BK=BK)
        return E
