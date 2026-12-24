import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_softmax_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    # Load X tile: (BLOCK_M, BLOCK_K)
    x_ptrs = X_ptr + rm[:, None] * K + rk[None, :]
    x_mask = (rm[:, None] < M)
    x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # Load W tile: (BLOCK_N, BLOCK_K)
    w_ptrs = W_ptr + rn[:, None] * K + rk[None, :]
    w_mask = (rn[:, None] < N)
    w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)

    # Compute X @ W.T manually: sum over K of x[m,k] * W[n,k]
    # x_tile: (BLOCK_M, BLOCK_K), w_tile: (BLOCK_N, BLOCK_K)
    # Result: (BLOCK_M, BLOCK_N)
    acc = tl.sum(x_tile[:, None, :] * w_tile[None, :, :], axis=2).to(x_tile.dtype)

    # Load bias and add
    b_tile = tl.load(B_ptr + rn)
    acc = acc + b_tile[None, :].to(acc.dtype)

    # Clamp to [-1, 1]
    acc = tl.minimum(tl.maximum(acc, -1.0), 1.0)

    # Softmax over N (axis=1)
    max_val = tl.max(acc, 1)
    acc_exp = tl.exp(acc - max_val[:, None])
    sum_exp = tl.sum(acc_exp, 1)
    softmax_out = acc_exp / sum_exp[:, None]

    # Store result
    y_ptrs = Y_ptr + rm[:, None] * N + rn[None, :]
    y_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(y_ptrs, softmax_out, mask=y_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(input_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size

        W = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)

        grid = (triton.cdiv(M, BLOCK_M),)
        _linear_clamp_softmax_kernel[grid](
            x, W, b, y,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return y
