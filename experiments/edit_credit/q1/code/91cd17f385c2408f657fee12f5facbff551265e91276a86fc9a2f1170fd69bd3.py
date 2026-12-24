import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_expm1_leakyrelu_linear_kernel(
    X_ptr, W_ptr, B_LINEAR_ptr, BIAS_ptr, OUT_ptr,
    M, N, K,
    negative_slope,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused kernel: expm1 -> LeakyReLU -> Linear (matmul + bias) -> add bias"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Masks
    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        mask_k = rk < K

        # Load x tile: (BLOCK_M, BLOCK_K)
        x_ptrs = X_ptr + rm[:, None] * K + rk[None, :]
        x_mask = mask_m[:, None] & mask_k[None, :]
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

        # Apply expm1 then LeakyReLU
        x_tile = tl.math.expm1(x_tile)
        x_tile = tl.where(x_tile > 0, x_tile, x_tile * negative_slope)

        # Load W tile: W is (N, K) i.e. (out_features, in_features)
        # We need W.T which is (K, N), so W[n, k] accessed as W_ptr + rn[None,:]*K + rk[:,None]
        w_ptrs = W_ptr + rn[None, :] * K + rk[:, None]
        w_mask = mask_n[None, :] & mask_k[:, None]
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)

        # Matrix multiply: (BLOCK_M, BLOCK_K) @ (BLOCK_K, BLOCK_N)
        acc = tl.dot(x_tile, w_tile, acc)

    # Add linear bias and model bias
    bias_linear_ptrs = B_LINEAR_ptr + rn
    bias_linear = tl.load(bias_linear_ptrs, mask=mask_n, other=0.0)
    bias_ptrs = BIAS_ptr + rn
    bias = tl.load(bias_ptrs, mask=mask_n, other=0.0)

    acc = acc + bias_linear[None, :] + bias[None, :]

    # Store output
    out_ptrs = OUT_ptr + rm[:, None] * N + rn[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope, bias_shape):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features
        self.negative_slope = negative_slope

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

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
