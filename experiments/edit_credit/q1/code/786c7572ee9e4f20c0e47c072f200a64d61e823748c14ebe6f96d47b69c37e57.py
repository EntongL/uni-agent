import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elementwise_expm1_leakyrelu(
    X_ptr, Y_ptr,
    numel,
    negative_slope,
    BLOCK_SIZE: tl.constexpr,
):
    """Apply expm1 then LeakyReLU elementwise."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(X_ptr + offsets, mask=mask)
    # expm1: exp(x) - 1
    y = tl.exp(x) - 1.0
    # LeakyReLU
    y = tl.where(y < 0, y * negative_slope, y)
    tl.store(Y_ptr + offsets, y, mask=mask)


@triton.jit
def _fused_linear_bias(
    A_ptr, W_ptr, BL_bias_ptr, BM_bias_ptr, OUT_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused: out = A @ W^T + linear_bias + model_bias"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A_ptr.dtype.element_ty)

    for kk in range(0, K, BLOCK_K):
        rk = kk + tl.arange(0, BLOCK_K)
        a_mask = (rm < M)[:, None] & (rk < K)[None, :]
        a_tile = tl.load(A_ptr + rm[:, None] * K + rk[None, :], mask=a_mask, other=0.0)

        w_mask = (rk < K)[:, None] & (rn < N)[None, :]
        # W is (N, K), load W[n, k] transposed to (K, N)
        w_tile = tl.load(W_ptr + rn[None, :] * K + rk[:, None], mask=w_mask, other=0.0)

        acc = tl.dot(a_tile, w_tile, acc)

    # Add biases
    bn_mask = rn < N
    b_lin = tl.load(BL_bias_ptr + rn, mask=bn_mask, other=0.0)
    b_mod = tl.load(BM_bias_ptr + rn, mask=bn_mask, other=0.0)
    acc += (b_lin + b_mod)[None, :]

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
        numel = M * K

        x_contig = x.contiguous()
        W = self.linear.weight  # (N, K)
        B_linear = self.linear.bias  # (N,)
        B_model = self.bias  # (N,)

        # Step 1: elementwise expm1 + LeakyReLU
        Y = torch.empty((M, K), device=x.device, dtype=x.dtype)
        BLOCK_EW = 1024
        grid_ew = (triton.cdiv(numel, BLOCK_EW),)
        _elementwise_expm1_leakyrelu[grid_ew](
            x_contig, Y, numel,
            self.negative_slope,
            BLOCK_SIZE=BLOCK_EW,
        )

        # Step 2: fused linear + biases
        OUT = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_linear_bias[grid](
            Y, W, B_linear, B_model, OUT,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return OUT
