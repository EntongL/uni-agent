import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_baddbmm_kernel(
    A, B, C, bias, E,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    stride_em, stride_en,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = pid // (M // BLOCK_M)
    m_tile = pid % (M // BLOCK_M)

    offs_m = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptr = A + batch * stride_am
    b_ptr = B + batch * stride_bk * 0  # B indexed by [k, n] with batch stride
    # A: [batch, M, K]  -> a_ptr + offs_m * stride_am + offs_k * stride_ak
    # B: [batch, K, N]  -> b_ptr + offs_k * stride_bk + offs_n * stride_bn
    a_base = A + batch * M * K
    b_base = B + batch * K * N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_base + (offs_m[:, None]) * K + (k0 + offs_k)[None, :])
        a = tl.exp(a - 1.0)
        b = tl.load(b_base + (k0 + offs_k)[:, None] * N + offs_n[None, :])
        acc += tl.dot(a, b)

    bias_val = tl.load(bias + batch * M * N + offs_m[:, None] * N + offs_n[None, :])
    d = bias_val + acc
    c_val = tl.load(C + batch * M * N + offs_m[:, None] * N + offs_n[None, :])
    e = d * c_val
    tl.store(E + batch * M * N + offs_m[:, None] * N + offs_n[None, :], e)


def _launch(A, B, C, bias, E, M, N, K):
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 64
    grid = (A.shape[0] * (M // BLOCK_M),)
    _expm1_baddbmm_kernel[grid](
        A, B, C, bias, E,
        M, N, K,
        M * K, K,
        N, 1,
        N, 1,
        N, 1,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )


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
        E = torch.empty_like(C)
        _launch(A, B, C, self.bias, E, self.m, self.n, self.k)
        return E
