import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_kernel(A, Out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    a = tl.load(A + offs, mask=mask)
    tl.store(Out + offs, tl.exp(a) - 1.0, mask=mask)


@triton.jit
def _bmm_kernel(A, B, Bias, C, E,
                batch_size, m, n, k,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + (batch * m * k) + offs_m[:, None] * k + offs_k[None, :]
    b_ptrs = B + (batch * k * n) + offs_k[:, None] * n + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, k, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * n

    bias_ptrs = Bias + (batch * m * n) + offs_m[:, None] * n + offs_n[None, :]
    d = tl.load(bias_ptrs) + acc

    c_ptrs = C + (batch * m * n) + offs_m[:, None] * n + offs_n[None, :]
    c = tl.load(c_ptrs)
    e = d * c
    e_ptrs = E + (batch * m * n) + offs_m[:, None] * n + offs_n[None, :]
    tl.store(e_ptrs, e)


def _next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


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
        A_e = torch.empty_like(A)
        numel = A.numel()
        BLOCK = 1024
        grid_e = (numel // BLOCK + 1,)
        _expm1_kernel[grid_e](A, A_e, numel, BLOCK=BLOCK)

        E = torch.empty_like(C)
        BM = _next_pow2(self.m)
        BN = _next_pow2(self.n)
        BK = 64
        grid = (self.m // BM, self.n // BN, self.batch_size)
        _bmm_kernel[grid](A_e, B, self.bias, C, E,
                          self.batch_size, self.m, self.n, self.k,
                          BM=BM, BN=BN, BK=BK,
                          num_warps=8)
        return E
