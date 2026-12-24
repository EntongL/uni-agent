import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BLOCK_N
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    rm = m_start + tl.arange(0, BLOCK_M)
    rn = n_start + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + rm[:, None] * K + rk[None, :])
        b = tl.load(w_ptr + rn[:, None] * K + rk[None, :])
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(bias_ptr + rn)
    result = acc + bias[None, :]
    result = tl.math.tanh(result)
    # tanh approximation for gelu
    c = 0.7978845608028654
    inner = c * (result + 0.044715 * result * result * result)
    result = 0.5 * result * (1.0 + tl.math.tanh(inner))

    tl.store(out_ptr + rm[:, None] * N + rn[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        M, N, K = x.shape[0], x.shape[1], x.shape[1]
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = ((M // BLOCK_M) * (N // BLOCK_N),)
        _linear_tanh_gelu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
