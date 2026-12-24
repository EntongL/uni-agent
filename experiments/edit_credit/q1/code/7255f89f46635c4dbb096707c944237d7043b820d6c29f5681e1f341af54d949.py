import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_expm1_leakyrelu_linear_kernel(
    X_ptr, W_ptr, B_linear_ptr, B_model_ptr, OUT_ptr,
    M, N, K,
    negative_slope,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused kernel: expm1 -> LeakyReLU -> Linear(x@W^T+b) -> +bias_model"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Accumulator for the dot product
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for kk in range(0, K, BLOCK_K):
        rk = kk + tl.arange(0, BLOCK_K)
        # Load x tile: (BLOCK_M, BLOCK_K)
        x_mask_m = rm < M
        x_mask_k = rk < K
        x_mask = x_mask_m[:, None] & x_mask_k[None, :]
        x_tile = tl.load(X_ptr + rm[:, None] * K + rk[None, :], mask=x_mask, other=0.0)

        # Apply expm1
        x_tile = tl.exp(x_tile) - 1.0

        # Apply LeakyReLU
        x_tile = tl.where(x_tile < 0, x_tile * negative_slope, x_tile)

        # Load W tile: W is (N, K), we need W[n, k] for dot product
        # W_ptr + rn[None, :] * K + rk[:, None] gives (BLOCK_K, BLOCK_N)
        w_mask_n = rn < N
        w_mask_k = rk < K
        w_mask = w_mask_k[:, None] & w_mask_n[None, :]
        w_tile = tl.load(W_ptr + rn[None, :] * K + rk[:, None], mask=w_mask, other=0.0)

        # Dot product: (BLOCK_M, BLOCK_K) @ (BLOCK_K, BLOCK_N) -> (BLOCK_M, BLOCK_N)
        acc = tl.dot(x_tile, w_tile, acc)

    # Add linear bias: B_linear is (N,)
    bn_mask = rn < N
    b_linear = tl.load(B_linear_ptr + rn, mask=bn_mask, other=0.0)
    acc = acc + b_linear[None, :]

    # Add model bias: B_model is (N,)
    b_model = tl.load(B_model_ptr + rn, mask=bn_mask, other=0.0)
    acc = acc + b_model[None, :]

    # Store output
    out_mask = (rm < M)[:, None] & (rn < N)[None, :]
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

        x_contig = x.contiguous()
        W = self.linear.weight  # (N, K)
        B_linear = self.linear.bias  # (N,)
        B_model = self.bias  # (N,)

        OUT = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_expm1_leakyrelu_linear_kernel[grid](
            x_contig, W, B_linear, B_model, OUT,
            M, N, K,
            self.negative_slope,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return OUT
