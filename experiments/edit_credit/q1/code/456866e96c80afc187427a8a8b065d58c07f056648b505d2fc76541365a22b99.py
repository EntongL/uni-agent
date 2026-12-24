import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_baddbmm_kernel(
    A, B, Bias, C, Out,
    m, n, k,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_per_batch = (m // BM) * (n // BN)
    batch = pid // tiles_per_batch
    rem = pid % tiles_per_batch
    i = rem // (n // BN)
    j = rem % (n // BN)

    offs_m = i * BM + tl.arange(0, BM)
    offs_n = j * BN + tl.arange(0, BN)

    a_ptr = A + batch * m * k
    b_ptr = B + batch * k * n

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, k, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + offs_m[:, None] * k + offs_k[None, :])
        a = tl.exp(a) - 1.0
        b = tl.load(b_ptr + offs_k[:, None] * n + offs_n[None, :])
        acc += tl.dot(a, b)

    bias = tl.load(Bias + batch * m * n + offs_m[:, None] * n + offs_n[None, :])
    d = acc + bias

    c = tl.load(C + batch * m * n + offs_m[:, None] * n + offs_n[None, :])
    out = d * c

    tl.store(Out + batch * m * n + offs_m[:, None] * n + offs_n[None, :], out)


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
        batch_size = A.shape[0]
        m = A.shape[1]
        k = A.shape[2]
        n = B.shape[2]

        out = torch.empty((batch_size, m, n), device=A.device, dtype=torch.float32)

        BM = min(64, m)
        BN = min(64, n)
        BK = min(64, k)

        grid = (batch_size * (m // BM) * (n // BN),)
        _expm1_baddbmm_kernel[grid](
            A, B, self.bias, C, out,
            m, n, k,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
