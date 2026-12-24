import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_expm1_lrelu_linear_bias(
    X_ptr, W_ptr, BL_bias_ptr, BM_bias_ptr, OUT_ptr,
    M, N, K,
    negative_slope,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single fused kernel: expm1 -> LeakyReLU -> Linear(x@W^T+bl) -> +bm"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for kk in range(0, K, BLOCK_K):
        rk = kk + tl.arange(0, BLOCK_K)
        # Load x tile: (BLOCK_M, BLOCK_K)
        a_mask = (rm < M)[:, None] & (rk < K)[None, :]
        a_tile = tl.load(X_ptr + rm[:, None] * K + rk[None, :], mask=a_mask, other=0.0)

        # Fused expm1 + LeakyReLU on the loaded tile
        a_tile = tl.exp(a_tile) - 1.0
        a_tile = tl.where(a_tile < 0, a_tile * negative_slope, a_tile)

        # Load W tile transposed: W is (N, K), we need (BLOCK_K, BLOCK_N)
        w_mask = (rk < K)[:, None] & (rn < N)[None, :]
        w_tile = tl.load(W_ptr + rn[None, :] * K + rk[:, None], mask=w_mask, other=0.0)

        # Accumulate dot product
        acc = tl.dot(a_tile, w_tile, acc)

    # Add linear bias and model bias
    bn_mask = rn < N
    b_lin = tl.load(BL_bias_ptr + rn, mask=bn_mask, other=0.0)
    b_mod = tl.load(BM_bias_ptr + rn, mask=bn_mask, other=0.0)
    acc += (b_lin + b_mod)[None, :]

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

        BM = 32
        BN = 64
        BK = 64

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_expm1_lrelu_linear_bias[grid](
            x_contig, W, B_linear, B_model, OUT,
            M, N, K,
            self.negative_slope,
            BLOCK_M=BM,
            BLOCK_N=BN,
            BLOCK_K=BK,
        )
        return OUT
