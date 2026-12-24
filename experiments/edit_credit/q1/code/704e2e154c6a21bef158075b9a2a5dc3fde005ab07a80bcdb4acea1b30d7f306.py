import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_nansum_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # W is [N, K] (out_features, in_features)
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    # add linear bias (length N)
    lb = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + lb[None, :]

    # SiLU
    acc = acc * tl.sigmoid(acc)

    # nansum over dim=1 (the N / out_features axis)
    row_sum = tl.sum(acc, axis=1)

    # add self.bias (length M)
    bias = tl.load(bias_ptr + offs_m, mask=m_mask, other=0.0)
    result = row_sum + bias

    tl.store(out_ptr + offs_m, result, mask=m_mask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        out = torch.empty((M,), device=x.device, dtype=torch.float32)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N),)
        _linear_silu_nansum_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
