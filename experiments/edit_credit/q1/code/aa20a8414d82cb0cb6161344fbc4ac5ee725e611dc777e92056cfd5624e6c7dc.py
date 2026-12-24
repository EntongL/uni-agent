import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_bias_kernel(
    A, B, Bias, Out,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = A + (offs_m[:, None] * K) + offs_k[None, :]
    # B is [N, K] (weight); compute A @ B.T
    b_ptrs = B + (offs_n[None, :] * K) + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = Out + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        M = x.shape[0]
        dev = x.device

        # First linear: x @ W1.T + b1 -> hidden [M, hidden_size]
        h = torch.empty((M, self.hidden_size), device=dev, dtype=torch.float32)
        grid1 = (triton.cdiv(M, 64) * triton.cdiv(self.hidden_size, 64),)
        _mm_bias_kernel[grid1](
            x, self.linear1.weight, self.linear1.bias, h,
            M, self.hidden_size, self.input_size,
            BM=64, BN=64, BK=32,
        )

        # Second linear: h @ W2.T + b2 -> output [M, output_size]
        out = torch.empty((M, self.output_size), device=dev, dtype=torch.float32)
        grid2 = (triton.cdiv(M, 64) * triton.cdiv(self.output_size, 64),)
        _mm_bias_kernel[grid2](
            h, self.linear2.weight, self.linear2.bias, out,
            M, self.output_size, self.hidden_size,
            BM=64, BN=64, BK=32,
        )
        return out
