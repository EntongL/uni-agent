import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_type)
    for k in range(0, K, BLOCK_K):
        a = tl.load(x_ptr + (m_start + tl.arange(0, BLOCK_M))[:, None] * K + (k + tl.arange(0, BLOCK_K))[None, :])
        bmat = tl.load(w_ptr + (k + tl.arange(0, BLOCK_K))[:, None] * N + (n_start + tl.arange(0, BLOCK_N))[None, :])
        acc += a @ bmat

    bias = tl.load(b_ptr + n_start + tl.arange(0, BLOCK_N))
    acc += bias[None, :]

    acc = tl.math.tanh(acc)

    # exact gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
    gelu = 0.5 * acc * (1 + tl.math.erf(acc * 0.7071067811865476))

    tl.store(out_ptr + (m_start + tl.arange(0, BLOCK_M))[:, None] * N + (n_start + tl.arange(0, BLOCK_N))[None, :], gelu)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        out = torch.empty_like(x)
        M, K = x.shape
        N = weight.shape[0]
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (M // BLOCK_M, N // BLOCK_N)
        _linear_tanh_gelu_kernel[grid](x, weight, bias, out, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K)
        return out
