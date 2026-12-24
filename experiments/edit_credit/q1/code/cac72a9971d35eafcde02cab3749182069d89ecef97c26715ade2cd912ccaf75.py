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
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(W + offs_n[None, :] * K + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    out = tl.minimum(tl.maximum(acc, 0.0), 1.0)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _cat_kernel(X, Out, M, N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid
    offs_n = tl.arange(0, N)
    x = tl.load(X + offs_m * N + offs_n)
    tl.store(Out + offs_m * (2 * N) + offs_n, x)
    tl.store(Out + offs_m * (2 * N) + N + offs_n, x)


class ModelNew(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        h1 = torch.empty((M, self.hidden_dim), device=x.device, dtype=torch.float32)
        h2 = torch.empty((M, self.output_dim), device=x.device, dtype=torch.float32)
        out = torch.empty((M, 2 * self.output_dim), device=x.device, dtype=torch.float32)

        w1 = self.layer1.weight
        b1 = self.layer1.bias
        w2 = self.layer2.weight
        b2 = self.layer2.bias

        BM, BN, BK = 64, 64, 32
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(self.hidden_dim, BN),)
        _linear_kernel[grid1](x, w1, b1, h1, M, self.hidden_dim, self.input_dim,
                              BM=BM, BN=BN, BK=BK)
        grid2 = (triton.cdiv(M, BM) * triton.cdiv(self.output_dim, BN),)
        _linear_kernel[grid2](h1, w2, b2, h2, M, self.output_dim, self.hidden_dim,
                              BM=BM, BN=BN, BK=BK)
        _cat_kernel[(M,)](h2, out, M, N=self.output_dim)
        return out
