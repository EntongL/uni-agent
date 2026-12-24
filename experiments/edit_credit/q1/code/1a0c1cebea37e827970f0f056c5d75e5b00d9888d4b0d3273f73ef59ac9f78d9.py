import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(x_ptr, w1_ptr, b1_ptr, out_ptr,
                         M, N, K,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w1_ptr + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(b1_ptr + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    result = tl.maximum(result, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _linear_clamp_kernel(h_ptr, w2_ptr, b2_ptr, out_ptr,
                         M, N, K,
                         clamp_min, clamp_max,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        h = tl.load(h_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w2_ptr + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(h, w)

    bias = tl.load(b2_ptr + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    result = tl.minimum(tl.maximum(result, clamp_min), clamp_max)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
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
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        w1 = self.module_dict["linear1"].weight
        b1 = self.module_dict["linear1"].bias
        w2 = self.module_dict["linear2"].weight
        b2 = self.module_dict["linear2"].bias

        hidden = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM, BN, BK = 64, 64, 32
        grid1 = (tl.cdiv(M, BM) * tl.cdiv(N, BN),)
        _linear_relu_kernel[(grid1,)](x, w1, b1, hidden, M, N, K,
                                      BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        out = torch.empty((M, K), device=x.device, dtype=torch.float32)
        grid2 = (tl.cdiv(M, BM) * tl.cdiv(K, BN),)
        _linear_clamp_kernel[(grid2,)](hidden, w2, b2, out, M, K, N,
                                       self.clamp_min, self.clamp_max,
                                       BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return out
