import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_bias_kernel(X, W, Bias, Out,
                     M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Out[m, n] = Bias[n] + sum_k X[m, k] * W[n, k]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m % M, BM), BM)
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n % N, BN), BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
                    other=0.0)
        w = tl.load(W + offs_n[None, :] * K + offs_k[:, None],
                    mask=(offs_n[None, :] < N) & (offs_k[:, None] < K),
                    other=0.0)
        acc += tl.dot(x, w)
    bias = tl.load(Bias + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _pool_kernel(H, Out,
                 M, N, O,
                 BS: tl.constexpr):
    # H: (M, N)  Out: (M, O)  adaptive avg pool over N -> O
    # out[m, o] = mean over the inclusive bin for output index o
    pid = tl.program_id(0)
    m = pid // O
    o = pid % O
    # bin boundaries (inclusive) matching torch adaptive avg pool
    s0 = (o * N) // O
    s1 = ((o + 1) * N) // O
    offs = s0 + tl.arange(0, BS)
    mask = offs < s1
    vals = tl.load(H + m * N + offs, mask=mask, other=0.0)
    cnt = tl.sum(tl.where(mask, 1.0, 0.0))
    res = tl.sum(vals) / cnt
    tl.store(Out + m * O + o, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, pool_kernel_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.pool_kernel_size = pool_kernel_size
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.bias = nn.Parameter(torch.randn(hidden_size))
        self.adaptive_avg_pool = nn.AdaptiveAvgPool1d(output_size)

    def forward(self, x, mat):
        dev = x.device
        M, K = x.shape
        N = self.hidden_size
        O = self.output_size

        h = torch.empty((M, N), device=dev, dtype=x.dtype)
        BM, BN, BK = 32, 64, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_bias_kernel[grid](x, self.weight, self.bias, h, M, N, K,
                              BM=BM, BN=BN, BK=BK)

        out = torch.empty((M, O), device=dev, dtype=x.dtype)
        BS = max(1, triton.cdiv(N, 1))
        BS = min(N, 256)
        _pool_kernel[(M * O,)](h, out, M, N, O, BS=BS)
        return out
