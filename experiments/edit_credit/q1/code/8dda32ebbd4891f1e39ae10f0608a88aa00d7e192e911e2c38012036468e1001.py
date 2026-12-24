import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _fused_linear_clamp_softmax(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)

    # Load x row: (BLOCK_K,)
    x_row = tl.load(x_ptr + pid_m * K + offs_k)

    # Load W tile: (BLOCK_N, BLOCK_K) — W is stored as (N, K)
    w_tile = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])

    # Mask for K and N dimensions (in case of padding)
    k_mask = offs_k < K
    n_mask = offs_n < N
    x_masked = tl.where(k_mask[None, :], x_row[None, :], 0.0)  # (1, BLOCK_K) broadcast
    # Actually x_row is (BLOCK_K,), w_tile is (BLOCK_N, BLOCK_K)
    # We need to zero out padded k positions
    x_row_safe = tl.where(offs_k < K, x_row, 0.0)  # (BLOCK_K,)

    # Compute: acc[n] = sum_k x[k] * w[n, k]
    # x_row_safe: (BLOCK_K,), w_tile: (BLOCK_N, BLOCK_K)
    acc = tl.sum(x_row_safe[None, :] * w_tile, axis=1)  # (BLOCK_N,)

    # Add bias
    b_val = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + b_val

    # Clamp to [-1, 1]
    acc = tl.maximum(tl.minimum(acc, 1.0), -1.0)

    # Softmax over N dimension
    acc_max = tl.max(acc, axis=0)
    acc_exp = tl.exp(acc - acc_max)
    acc_sum = tl.sum(acc_exp, axis=0)
    softmax_out = acc_exp / acc_sum

    # Store only valid N positions
    out_ptrs = out_ptr + pid_m * N + offs_n
    tl.store(out_ptrs, softmax_out, mask=n_mask)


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

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_N = triton.next_power_of_2(N)

        _fused_linear_clamp_softmax[(M,)](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return out
