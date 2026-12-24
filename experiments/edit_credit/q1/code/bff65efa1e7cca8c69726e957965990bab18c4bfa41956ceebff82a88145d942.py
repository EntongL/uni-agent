import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(X, W1, B1, Y, M, K, N,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        offs_k = k * BK + tl.arange(0, BK)
        k_mask = offs_k < K
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(W1 + offs_n[None, :] * K + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(B1 + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _linear_clamp_kernel(X, W2, B2, Out, M, K, N,
                         clamp_min, clamp_max,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        offs_k = k * BK + tl.arange(0, BK)
        k_mask = offs_k < K
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(W2 + offs_n[None, :] * K + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(B2 + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.minimum(tl.maximum(acc, clamp_min), clamp_max)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        w1 = self.module_dict["linear1"].weight
        b1 = self.module_dict["linear1"].bias
        w2 = self.module_dict["linear2"].weight
        b2 = self.module_dict["linear2"].bias
        M = x.shape[0]
        N1 = self.out_features
        K1 = self.in_features
        N2 = self.in_features
        K2 = self.out_features
        y = torch.empty((M, N1), device=x.device, dtype=torch.float32)
        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)
        BM, BN, BK = 32, 32, 32
        grid1 = ((M // BM) * (N1 // BN),)
        _linear_relu_kernel[grid1](x, w1, b1, y, M, K1, N1, BM=BM, BN=BN, BK=BK)
        grid2 = ((M // BM) * (N2 // BN),)
        _linear_clamp_kernel[grid2](y, w2, b2, out, M, K2, N2,
                                    self.clamp_min, self.clamp_max,
                                    BM=BM, BN=BN, BK=BK)
        return out
