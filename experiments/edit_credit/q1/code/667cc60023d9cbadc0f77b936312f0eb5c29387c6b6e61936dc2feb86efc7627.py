import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_add_kernel(
    x_ptr, w_ptr, lin_bias_ptr, extra_bias_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # w is [N, K]; out[m, n] = GELU(sum_k x[m,k]*w[n,k] + lin_bias[n]) + extra_bias[n]
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = w_ptr + offs_k[:, None] + offs_n[None, :] * K
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK
    lb = tl.load(lin_bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc += lb[None, :]
    extra = tl.load(extra_bias_ptr + offs_n, mask=n_mask, other=0.0)
    inner = 0.5 * acc * (1 + tl.math.tanh(0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)))
    result = inner + extra[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.linear.out_features), dtype=x.dtype, device=x.device)
        M = x.shape[0]
        N = self.linear.out_features
        K = self.linear.in_features
        BM = 64
        BN = 64
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _linear_gelu_add_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
