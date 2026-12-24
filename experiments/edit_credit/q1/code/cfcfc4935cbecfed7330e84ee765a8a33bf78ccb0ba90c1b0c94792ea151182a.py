import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    result = tl.where((x > 0) | (x < 1), 1.0, 0.0)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


@triton.jit
def _linear_bias_kernel(masked_ptr, weight_ptr, bias_ptr, out_ptr,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        a = tl.load(masked_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # weight is [out_features, in_features]; we need W[offs_n, offs_k]
        w = tl.load(weight_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(w))
    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        masked = torch.empty((M, K), device=x.device, dtype=torch.float32)
        _logical_or_kernel[(M,)](x, masked, K, BLOCK=K)
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM, BN, BK = 16, 64, 64
        grid = (M // BM, N // BN)
        _linear_bias_kernel[grid](masked, self.linear.weight, self.bias, out,
                                  M, N, K, BM=BM, BN=BN, BK=BK)
        return out
