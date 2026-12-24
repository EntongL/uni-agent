import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_kernel(
    A, B, bias, C, E,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # A: (batch, M, K), B: (batch, K, N), bias: (batch, M, N)
    # C: (batch, M, N), E: (batch, M, N)
    batch = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    a_base = A + batch * M * K
    b_base = B + batch * K * N
    bias_base = bias + batch * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(a_base + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(b_base + offs_k[:, None] * N + offs_n[None, :])
        # expm1 on A tile
        a_exp = tl.exp(a) - 1.0
        acc += tl.dot(a_exp, b)

    bias_tile = tl.load(bias_base + offs_m[:, None] * N + offs_n[None, :])
    c_tile = tl.load(C + batch * M * N + offs_m[:, None] * N + offs_n[None, :])
    d = bias_tile + acc
    e = d * c_tile
    tl.store(E + batch * M * N + offs_m[:, None] * N + offs_n[None, :], e)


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
        batch, M, K = A.shape
        N = B.shape[2]
        E = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
        BM = 32
        BN = 64
        BK = 32
        grid = (batch, M // BM, N // BN)
        _baddbmm_kernel[grid](
            A, B, self.bias, C, E,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return E
