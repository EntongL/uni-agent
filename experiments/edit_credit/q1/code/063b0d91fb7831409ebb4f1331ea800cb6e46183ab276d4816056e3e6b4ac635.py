import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                   M, N, K,
                                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = (N + BN - 1) // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, (K + BK - 1) // BK):
        offs_k = k * BK + tl.arange(0, BK)
        k_mask = offs_k < K
        x_tile = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w_tile = tl.load(w_ptr + (offs_n[:, None] * K) + offs_k[None, :],
                         mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # elu
    result = tl.where(acc > 0, acc, tl.exp(acc) - 1)

    # hardshrink with lambda=0.5 (default)
    result = tl.where(tl.abs(result) > 0.5, result, 0.0)

    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


def _cdiv(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        BM = 16
        BN = 64
        BK = 64
        grid = (_cdiv(M, BM) * _cdiv(N, BN),)
        _linear_elu_hardshrink_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
