import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                  N, M,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, N, BK):
        k_offs = k_start + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + offs_m[:, None] * N + k_offs[None, :],
                         mask=m_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptr + offs_n[:, None] * N + k_offs[None, :],
                         mask=(offs_n < N)[:, None], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + offs_n, mask=(offs_n < N), other=0.0)
    linear_out = acc + bias[None, :]

    # tanh
    t = tl.math.tanh(linear_out)

    # gelu with tanh approximation (might match NPU hardware better)
    # gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    sqrt_2_over_pi = 0.7978845608028654
    inner_tanh = tl.math.tanh(sqrt_2_over_pi * (t + 0.044715 * t * t * t))
    gelu_out = 0.5 * t * (1.0 + inner_tanh)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
             gelu_out.to(out_ptr.dtype.element_ty),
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
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _fused_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            N, M, BM=BM, BN=BN, BK=BK,
        )
        return out
