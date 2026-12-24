import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_baddbmm_kernel(
    A_ptr, B_ptr, bias_ptr, C_ptr, E_ptr,
    M, N, K,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_eb, stride_em, stride_en,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        a = tl.exp(a) - 1.0
        bmat = tl.load(b_ptrs)
        acc = tl.dot(a, bmat, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    bias_ptrs = bias_ptr + b * stride_eb + offs_m[:, None] * stride_em + offs_n[None, :] * stride_en
    bias = tl.load(bias_ptrs)
    c_ptrs = C_ptr + b * stride_eb + offs_m[:, None] * stride_em + offs_n[None, :] * stride_en
    c = tl.load(c_ptrs)
    result = (acc + bias) * c

    e_ptrs = E_ptr + b * stride_eb + offs_m[:, None] * stride_em + offs_n[None, :] * stride_en
    tl.store(e_ptrs, result)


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
        _, _, n = B.shape

        E = torch.empty_like(C)

        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 32

        grid = (m // BLOCK_M, n // BLOCK_N, batch_size)
        _expm1_baddbmm_kernel[grid](
            A, B, self.bias, C, E,
            m, n, k,
            A.stride(0), A.stride(1), A.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            E.stride(0), E.stride(1), E.stride(2),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return E
