import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_max_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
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
        x = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is (N, K)
        w = tl.load(w_ptr + (offs_n[:, None] * K) + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # tanh
    y = tl.math.exp(2.0 * acc)
    y = (y - 1.0) / (y + 1.0)

    # max over dim=1 (N) for each row m
    row_max = tl.max(y, axis=1)

    # store: only column 0 of this block writes if it covers n=0
    if pid_n == 0:
        tl.store(out_ptr + offs_m, row_max, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        w = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)
        M = x.shape[0]
        N = self.hidden_size
        K = self.input_size
        out = torch.empty((M,), device=x.device, dtype=torch.float32)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 64
        grid = (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N),)
        _linear_tanh_max_kernel[grid](
            x, w, b, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
