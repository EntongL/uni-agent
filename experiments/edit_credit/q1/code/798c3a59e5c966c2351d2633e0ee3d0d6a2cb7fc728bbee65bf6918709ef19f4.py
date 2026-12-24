import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_expm1_leakyrelu_linear_bias_kernel(
    X_ptr, W_ptr, LB_ptr, B_ptr, OUT_ptr,
    negative_slope,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        mask_k = rk < K

        # Load x tile: (BLOCK_M, BLOCK_K)
        x_mask = mask_m[:, None] & mask_k[None, :]
        x_tile = tl.load(X_ptr + rm[:, None] * K + rk[None, :], mask=x_mask, other=0.0)
        # Apply expm1: exp(x) - 1
        x_tile = tl.exp(x_tile) - 1.0
        # Apply leaky_relu
        x_tile = tl.where(x_tile > 0, x_tile, x_tile * negative_slope)

        # Load W tile: W is (N, K), we need (BLOCK_N, BLOCK_K)
        w_mask = mask_n[:, None] & mask_k[None, :]
        w_tile = tl.load(W_ptr + rn[:, None] * K + rk[None, :], mask=w_mask, other=0.0)

        # acc += x_tile (BLOCK_M, BLOCK_K) @ w_tile^T (BLOCK_K, BLOCK_N)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # Add biases
    lb_tile = tl.load(LB_ptr + rn, mask=mask_n, other=0.0)
    b_tile = tl.load(B_ptr + rn, mask=mask_n, other=0.0)
    acc += (lb_tile + b_tile)[None, :]

    # Store output
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(OUT_ptr + rm[:, None] * N + rn[None, :], acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope, bias_shape):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.negative_slope = negative_slope
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        BLOCK_M = min(triton.next_power_of_2(M), 32)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 128)

        # Ensure minimum block sizes for tl.dot
        BLOCK_M = max(BLOCK_M, 16)
        BLOCK_N = max(BLOCK_N, 16)
        BLOCK_K = max(BLOCK_K, 16)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_expm1_leakyrelu_linear_bias_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            self.negative_slope,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
