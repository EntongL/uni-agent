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

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M

    # Accumulator
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_type)

    # Loop over K in tiles of BLOCK_K
    for k_start in range(0, K, BLOCK_K):
        offs_k_cur = k_start + tl.arange(0, BLOCK_K)

        # Load X tile: (BLOCK_M, BLOCK_K)
        x_ptrs = X_ptr + offs_m[:, None] * K + offs_k_cur[None, :]
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)

        # Load W tile transposed: W is (N, K), we want (BLOCK_K, BLOCK_N)
        # W[n, k] is at W_ptr + n*K + k
        # We want element [k, n] = W[n, k] at W_ptr + n*K + k
        wT_ptrs = W_ptr + offs_n[None, :] * K + offs_k_cur[:, None]
        wT_tile = tl.load(wT_ptrs)  # (BLOCK_K, BLOCK_N)

        # acc += x_tile @ wT_tile: (BLOCK_M, BLOCK_K) @ (BLOCK_K, BLOCK_N)
        acc = tl.dot(x_tile, wT_tile, acc)

    # Load bias: (BLOCK_N,)
    b_ptrs = B_ptr + offs_n
    b_tile = tl.load(b_ptrs)
    acc = acc + b_tile[None, :]

    # Clamp to [-1, 1]
    acc = tl.maximum(tl.minimum(acc, 1.0), -1.0)

    # Softmax over N dimension (axis=1)
    row_max = tl.max(acc, 1)  # (BLOCK_M,)
    acc_exp = tl.exp(acc - row_max[:, None])
    row_sum = tl.sum(acc_exp, 1)  # (BLOCK_M,)
    softmax_out = acc_exp / row_sum[:, None]

    # Store output: (BLOCK_M, BLOCK_N)
    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, softmax_out, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(input_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.hidden_size

        W = self.linear.weight.contiguous()  # (N, K)
        B = self.linear.bias.contiguous()    # (N,)

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 16

        grid = (triton.cdiv(M, BLOCK_M),)
        _fused_linear_clamp_softmax_kernel[grid](
            x, W, B, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
