import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_clamp_softmax_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # X is (M, K), W is (N, K) -> we compute X @ W^T + B
    # Load X tile: (BLOCK_M, BLOCK_K)
    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    mask_x = mask_m[:, None]  # (BLOCK_M, 1) broadcast to (BLOCK_M, BLOCK_K)
    x_tile = tl.load(x_ptrs, mask=mask_x, other=0.0)

    # Load W tile: (BLOCK_N, BLOCK_K)
    w_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]
    mask_w = mask_n[:, None]
    w_tile = tl.load(w_ptrs, mask=mask_w, other=0.0)

    # Compute dot: (BLOCK_M, BLOCK_K) @ (BLOCK_K, BLOCK_N) -> (BLOCK_M, BLOCK_N)
    # W^T is (BLOCK_K, BLOCK_N)
    acc = tl.dot(x_tile, tl.trans(w_tile))

    # Load bias: (BLOCK_N,)
    b_ptrs = B_ptr + offs_n
    b_tile = tl.load(b_ptrs, mask=mask_n, other=0.0)
    acc = acc + b_tile[None, :]

    # Clamp to [-1, 1]
    acc = tl.maximum(tl.minimum(acc, 1.0), -1.0)

    # Softmax over N dimension (dim=1 of output)
    # Since BLOCK_N == N (32), the entire softmax dimension is in this tile
    row_max = tl.max(acc, 1)  # (BLOCK_M,)
    acc_exp = tl.exp(acc - row_max[:, None])
    row_sum = tl.sum(acc_exp, 1)  # (BLOCK_M,)
    softmax_out = acc_exp / row_sum[:, None]

    # Store output
    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask_out = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, softmax_out, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(input_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size

        W = self.linear.weight  # (N, K)
        B = self.linear.bias    # (N,)

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_linear_clamp_softmax_kernel[grid](
            x, W, B, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
