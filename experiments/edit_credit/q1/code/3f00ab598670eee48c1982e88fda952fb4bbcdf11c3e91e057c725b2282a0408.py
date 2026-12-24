import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # x tile: (BM, BK), x[m, k]
    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    # w tile loaded as (BK, BN): wt[k, n] = w[n, k]
    wt_ptrs = w_ptr + (offs_n[None, :] * K) + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        wt = tl.load(wt_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.sum(x[:, :, None] * wt[None, :, :], axis=1)
        x_ptrs += BK
        wt_ptrs += BK

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


def _linear(x, weight, bias):
    # x: (M, K), weight: (N, K), bias: (N,) -> out: (M, N)
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM, BN, BK = 16, 16, 16
    grid = ((M + BM - 1) // BM) * ((N + BN - 1) // BN)
    _linear_kernel[(grid,)](x, weight, bias, out, M, N, K,
                            BM=BM, BN=BN, BK=BK)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        h = _linear(x, self.weight1, self.bias1)
        out = _linear(h, self.weight2, self.bias2)
        return out
