import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _act_kernel(X, Y, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    # tanh(x) in fp32
    e = tl.exp(-2.0 * x)
    y = (1.0 - e) / (1.0 + e)
    # hardswish(y) = y * clamp(y+3, 0, 6) / 6
    r = tl.maximum(tl.minimum(y + 3.0, 6.0), 0.0)
    y = y * r / 6.0
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _gemm_bias_kernel(
    A,      # *f32 [M, K]  activated input (contiguous)
    W,      # *f32 [N, K]  nn.Linear weight (row-major)
    BIAS,   # *f32 [N]
    Out,    # *f32 [M, N]
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    # out[m,n] = sum_k A[m,k] * W[n,k]  -> b[k,n] = W[n,k]
    b_ptrs = W + offs_k[:, None] + offs_n[None, :] * K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        k_mask = offs_k < K
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(BIAS + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features

        y = torch.empty_like(x)
        total = M * K
        BLOCK_SIZE = 256
        _act_kernel[(triton.cdiv(total, BLOCK_SIZE),)](x, y, total, BLOCK_SIZE=BLOCK_SIZE)

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM = min(64, triton.next_power_of_2(max(M, 16)))
        BN = min(64, triton.next_power_of_2(max(N, 16)))
        BK = min(64, triton.next_power_of_2(K))
        BM = max(BM, 16)
        BN = max(BN, 16)
        BK = max(BK, 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_bias_kernel[grid](
            y,
            self.linear.weight,
            self.linear.bias,
            out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
