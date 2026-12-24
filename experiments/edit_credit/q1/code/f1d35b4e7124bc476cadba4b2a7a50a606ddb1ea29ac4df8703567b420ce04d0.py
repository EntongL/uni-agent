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
    rk = tl.arange(0, BLOCK_K)

    a_ptr = x_ptr + rm[:, None] * K + rk[None, :]
    b_ptr = w_ptr + rn[:, None] * K + rk[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr)
        b = tl.load(b_ptr)
        acc += tl.dot(a.to(tl.float32), tl.trans(b).to(tl.float32))
        a_ptr += BLOCK_K
        b_ptr += BLOCK_K

    bias = tl.load(bias_ptr + rn)
    result = acc + bias[None, :]
    result = tl.math.tanh(result)
    result = 0.5 * result * (1.0 + tl.math.erf(result * 0.7071067811865475))

    tl.store(out_ptr + rm[:, None] * N + rn[None, :], result.to(x_ptr.dtype))


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        M, N, K = x.shape[0], x.shape[1], x.shape[1]
        BLOCK_M = 128
        BLOCK_N = 128
        BLOCK_K = 64
        grid = ((M // BLOCK_M) * (N // BLOCK_N),)
        _linear_tanh_gelu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=8,
        )
        return out
