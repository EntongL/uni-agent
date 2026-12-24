import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             N, M,
                             BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    # x is [M, N], we need x[offs_m, :] @ w[:, offs_n]
    # w is [N, N] (nn.Linear weight), out = x @ w.T + b
    # Load x tile [BM, N] in chunks and w tile [N, BN]
    acc = tl.zeros((BM, BN), dtype=torch.float32)
    for k_start in range(0, N, BN):
        k_offs = k_start + tl.arange(0, BN)
        x_tile = tl.load(x_ptr + offs_m[:, None] * N + k_offs[None, :],
                         mask=m_mask[:, None], other=0.0)
        # w.T[k, n] = w[n, k]
        w_tile = tl.load(w_ptr + offs_n[:, None] * N + k_offs[None, :],
                         mask=(offs_n < N)[:, None], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + offs_n, mask=(offs_n < N), other=0.0)
    result = acc + bias[None, :]
    # tanh
    result = tl.math.tanh(result)
    # gelu (tanh approximation? reference uses F.gelu default = erf-based)
    # F.gelu default: 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt_2_over_pi = 0.7978845608028654
    # Use erf-based gelu to match PyTorch default
    inner = result * (0.5 + 0.5 * tl.math.erf(result * 0.7071067811865476))
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
             inner.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        M = x.shape[0]
        BM = 32
        BN = 32
        grid = ((M // BM) * (N // BN),)
        _linear_tanh_gelu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            N, M, BM=BM, BN=BN,
        )
        return out
