import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_gelu_relu_linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n_blocks = N // BLOCK_N
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    x_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, N, BLOCK_K):
        # xk: [BLOCK_M, BLOCK_K]
        xk = tl.load(x_ptr + (m_start + tl.arange(0, BLOCK_M))[:, None] * N + (k + tl.arange(0, BLOCK_K))[None, :])
        # exact gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
        xk = 0.5 * xk * (1 + tl.erf(xk * 0.7071067811865475))
        # relu
        xk = tl.maximum(xk, 0)
        # W is [N, N], out = x @ W.T, so out[m][n] = sum_k x[m][k] * W[n][k]
        # Load W[n_start:n_start+BLOCK_N, k:k+BLOCK_K] -> shape [BLOCK_N, BLOCK_K]
        wk = tl.load(w_ptr + (n_start + tl.arange(0, BLOCK_N))[:, None] * N + (k + tl.arange(0, BLOCK_K))[None, :])
        # transpose to [BLOCK_K, BLOCK_N]
        x_acc += tl.dot(xk, tl.trans(wk))

    bias = tl.load(b_ptr + n_start + tl.arange(0, BLOCK_N))
    x_acc += bias

    tl.store(out_ptr + (m_start + tl.arange(0, BLOCK_M))[:, None] * N + (n_start + tl.arange(0, BLOCK_N))[None, :], x_acc)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = ((M // BLOCK_M) * (N // BLOCK_N),)
        _fused_gelu_relu_linear_kernel[grid](x, self.linear.weight, self.linear.bias, out, N, BLOCK_M, BLOCK_N, BLOCK_K)
        return out
