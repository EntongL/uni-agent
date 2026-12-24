import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, Out, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(X + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(W + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    tl.store(Out + (offs_m[:, None] * N) + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _tanh_div_kernel(X, Out, M, N,
                     BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N
    mask = m_mask[:, None] & n_mask[None, :]
    x = tl.load(X + (offs_m[:, None] * N) + offs_n[None, :], mask=mask, other=0.0)
    y = tl.math.tanh(x) * 0.5
    tl.store(Out + (offs_m[:, None] * N) + offs_n[None, :], y, mask=mask)


@triton.jit
def _linear1_kernel(X, W, B, Out, M, N, K,
                    BM: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    m_mask = offs_m < M
    offs_n = tl.arange(0, N)
    acc = tl.zeros((BM, N), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(X + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(W + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=k_mask[:, None], other=0.0)
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)
    bias = tl.load(B + offs_n)
    acc += bias[None, :]
    tl.store(Out + (offs_m[:, None] * N) + offs_n[None, :], acc,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size

        h = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM, BN, BK = 32, 32, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_kernel[grid](
            x, self.input_layer.weight, self.input_layer.bias, h,
            M, N, K, BM=BM, BN=BN, BK=BK,
        )

        t = torch.empty((M, N), device=x.device, dtype=torch.float32)
        _tanh_div_kernel[(triton.cdiv(M, 32), triton.cdiv(N, 32))](
            h, t, M, N, BM=32, BN=32,
        )

        out = torch.empty((M, 1), device=x.device, dtype=torch.float32)
        BM2 = 32
        _linear1_kernel[(triton.cdiv(M, BM2),)](
            t, self.output_layer.weight, self.output_layer.bias, out,
            M, 1, N, BM=BM2, BK=32,
        )
        return out
