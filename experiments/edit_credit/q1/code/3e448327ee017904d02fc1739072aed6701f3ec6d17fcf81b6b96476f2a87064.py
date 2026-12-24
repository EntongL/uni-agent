import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cols = pid * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + cols, mask=mask, other=0.0)
    result = tl.where((x > 0) | (x < 1), 1.0, 0.0)
    tl.store(out_ptr + cols, result, mask=mask)


@triton.jit
def _linear_bias_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                         M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # w is [N, K] (nn.Linear weight), so w[n, k]
        b = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(bias_ptr + offs_n)
    result = acc + bias[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features

        mask = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        _logical_or_kernel[(1,)](x, mask, K, BLOCK=512)

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM, BN, BK = 16, 256, 64
        grid = ((M // BM) * (N // BN),)
        _linear_bias_kernel[grid](mask, self.linear.weight, self.bias, out,
                                  M, N, K, BM=BM, BN=BN, BK=BK)
        return out
