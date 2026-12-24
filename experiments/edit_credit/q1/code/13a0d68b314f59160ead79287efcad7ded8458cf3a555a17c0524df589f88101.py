import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_expm1_kernel(
    A_ptr, B_ptr, C_ptr, Bias_ptr, Out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    batch = pid // num_n
    pid_n = pid % num_n

    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    a_base = A_ptr + batch * M * K
    b_base = B_ptr + batch * K * N
    c_base = C_ptr + batch * M * N
    bias_base = Bias_ptr + batch * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a_ptrs = a_base + (offs_m[:, None] * K) + (k0 + offs_k)[None, :]
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        a = tl.exp(a) - 1.0
        b_ptrs = b_base + (k0 + offs_k)[:, None] * N + offs_n[None, :]
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)

    bias_ptrs = bias_base + offs_m[:, None] * N + offs_n[None, :]
    bias = tl.load(bias_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    d = bias + acc

    c_ptrs = c_base + offs_m[:, None] * N + offs_n[None, :]
    c = tl.load(c_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    out = d * c

    out_ptrs = Out_ptr + batch * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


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
        batch, m, k = A.shape
        n = B.shape[2]
        out = torch.empty((batch, m, n), device=A.device, dtype=torch.float32)

        BM = 64
        BN = 128
        BK = 64
        num_n = (n + BN - 1) // BN
        grid = (batch * num_n,)

        _baddbmm_expm1_kernel[grid](
            A, B, C, self.bias, out,
            m, n, k,
            BM=BM, BN=BN, BK=BK,
            num_warps=8,
        )
        return out
