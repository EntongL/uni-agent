import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elemwise_expm1_leakyrelu(
    X_ptr, Y_ptr,
    n_elements,
    negative_slope,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    # expm1(x) = exp(x) - 1
    y = tl.exp(x) - 1.0
    # leaky relu
    y = tl.where(y > 0, y, y * negative_slope)
    tl.store(Y_ptr + offsets, y, mask=mask)


@triton.jit
def _matmul_bias_add(
    A_ptr, W_ptr, LB_ptr, B_ptr, OUT_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        mask_k = rk < K

        a_mask = mask_m[:, None] & mask_k[None, :]
        a_tile = tl.load(A_ptr + rm[:, None] * K + rk[None, :], mask=a_mask, other=0.0)

        w_mask = mask_n[:, None] & mask_k[None, :]
        # W is (N, K) layout, we need W[rn, rk] for dot product
        w_tile = tl.load(W_ptr + rn[:, None] * K + rk[None, :], mask=w_mask, other=0.0)

        acc += tl.dot(a_tile, tl.trans(w_tile))

    # Add linear bias and model bias
    lb_tile = tl.load(LB_ptr + rn, mask=mask_n, other=0.0)
    b_tile = tl.load(B_ptr + rn, mask=mask_n, other=0.0)
    combined_bias = (lb_tile + b_tile)[None, :]
    acc += combined_bias

    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(OUT_ptr + rm[:, None] * N + rn[None, :], acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope, bias_shape):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._negative_slope = float(negative_slope)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self._out_features
        neg_slope = self._negative_slope

        # Step 1: elementwise expm1 + leakyrelu
        act = torch.empty_like(x)
        total_elements = M * K
        BLOCK_ELEM = 1024
        grid_elem = (triton.cdiv(total_elements, BLOCK_ELEM),)
        _elemwise_expm1_leakyrelu[grid_elem](
            x, act, total_elements, neg_slope,
            BLOCK_SIZE=BLOCK_ELEM,
        )

        # Step 2: matmul + bias add
        BLOCK_M = max(min(triton.next_power_of_2(M), 64), 16)
        BLOCK_N = max(min(triton.next_power_of_2(N), 64), 16)
        BLOCK_K = max(min(triton.next_power_of_2(K), 64), 16)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        grid_mm = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _matmul_bias_add[grid_mm](
            act, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
