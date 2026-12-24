import math
import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _fused_expm1_leakyrelu_linear_kernel(
    X_ptr, W_ptr, b_linear_ptr, b_extra_ptr, Out_ptr,
    M, N, K,
    negative_slope,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k_base = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=torch.float32)

    for k_start in range(0, K, BLOCK_K):
        k_offsets = k_start + offs_k_base
        mask_k = k_offsets < K

        # Load X tile: (BLOCK_M, BLOCK_K)
        x_ptrs = X_ptr + offs_m[:, None] * K + k_offsets[None, :]
        x_mask = mask_m[:, None] & mask_k[None, :]
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

        # Apply expm1: exp(x) - 1, then leaky_relu
        x_act = tl.exp(x_tile) - 1.0
        x_act = tl.where(x_act > 0, x_act, negative_slope * x_act)

        # Load W tile transposed: (BLOCK_K, BLOCK_N)
        # W is stored as (N, K), so W[n, k] is at W_ptr + n*K + k
        # We want w_tile[k, n] = W[n, k]
        w_ptrs = W_ptr + offs_n[None, :] * K + k_offsets[:, None]
        w_mask = mask_k[:, None] & mask_n[None, :]
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)

        acc += tl.dot(x_act, w_tile)

    # Load and add biases
    bias_l = tl.load(b_linear_ptr + offs_n, mask=mask_n, other=0.0)
    bias_e = tl.load(b_extra_ptr + offs_n, mask=mask_n, other=0.0)

    acc += (bias_l + bias_e)[None, :]

    # Store output
    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope, bias_shape):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.negative_slope = negative_slope

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 32)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 32)

        # Ensure minimum block sizes for tl.dot (16)
        BLOCK_M = max(BLOCK_M, 16)
        BLOCK_N = max(BLOCK_N, 16)
        BLOCK_K = max(BLOCK_K, 16)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _fused_expm1_leakyrelu_linear_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K,
            self.negative_slope,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
