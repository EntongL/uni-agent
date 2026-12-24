import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_clamp_softmax_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        k_offsets = k_start + offs_k
        k_mask = k_offsets < K

        x_ptrs = X_ptr + offs_m[:, None] * K + k_offsets[None, :]
        x_mask = (offs_m[:, None] < M) & (k_mask[None, :])
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

        w_ptrs = W_ptr + offs_n[None, :] * K + k_offsets[:, None]
        w_mask = (offs_n[None, :] < N) & (k_mask[:, None])
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)  # (BLOCK_K, BLOCK_N)

        acc += tl.dot(x_tile, w_tile)

    b_ptrs = B_ptr + offs_n
    b_mask = offs_n < N
    b_tile = tl.load(b_ptrs, mask=b_mask, other=0.0)

    acc += b_tile[None, :]
    acc = tl.clamp(acc, -1.0, 1.0)

    max_val = tl.max(acc, axis=1)
    acc_exp = tl.exp(acc - max_val[:, None])
    sum_exp = tl.sum(acc_exp, axis=1)
    softmax_out = acc_exp / sum_exp[:, None]

    y_ptrs = Y_ptr + offs_m[:, None] * N + offs_n[None, :]
    y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(y_ptrs, softmax_out, mask=y_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(input_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size

        W = self.linear.weight
        b = self.linear.bias

        Y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 16

        grid = (triton.cdiv(M, BLOCK_M),)
        _fused_linear_clamp_softmax_kernel[grid](
            x, W, b, Y,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return Y
