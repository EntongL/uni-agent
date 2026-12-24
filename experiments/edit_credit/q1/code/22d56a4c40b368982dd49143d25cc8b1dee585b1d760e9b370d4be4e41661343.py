import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    mask_m = rm < M
    mask_n = rn < N

    # x is (M, K) row-major: x[i, k] at x_ptr + i*K + k
    # We want x_tile shape (BLOCK_M, BLOCK_K)
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]

    # W is (N, K) row-major: W[j, k] at w_ptr + j*K + k
    # We need w_tile shape (BLOCK_K, BLOCK_N) for dot(x_tile (M,K), w_tile (K,N))
    # w_tile[k_idx, n_idx] = W[rn[n_idx], rk[k_idx]] = w_ptr + rn[n_idx]*K + rk[k_idx]
    w_ptrs = w_ptr + rk[:, None] + rn[None, :] * K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)

    for _k_range in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = rk < (K - _k_range * BLOCK_K)  # not quite right for general, use absolute
        # Use absolute k index for masking
        k_abs = _k_range * BLOCK_K + rk
        k_valid = k_abs < K

        x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & k_valid[None, :], other=0.0)
        w_tile = tl.load(w_ptrs, mask=k_valid[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(x_tile, w_tile, acc)

        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K  # rk advances by BLOCK_K in the k dimension (first dim of w_ptrs)

    # Add bias: b[j] at b_ptr + j, shape (BLOCK_N,)
    if HAS_BIAS:
        bias_vals = tl.load(b_ptr + rn, mask=mask_n, other=0.0)
        acc += bias_vals[None, :]

    # ReLU
    acc = tl.maximum(acc, tl.zeros((BLOCK_M, BLOCK_N), dtype=acc.dtype))

    # out is (M, N) row-major: out[i, j] at out_ptr + i*N + j
    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        # Match reference: create nn.Linear to get same initialized params
        self.linear = nn.Linear(in_features, out_features, bias)
        self.relu = nn.ReLU()

    def forward(self, x):
        x_orig = x
        M, K = x.shape[0], x.shape[1]
        N = self.out_features

        weight = self.linear.weight  # (N, K)
        bias = self.linear.bias if self.has_bias else None

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        # Ensure minimum dot dimensions
        BLOCK_M = max(BLOCK_M, 16)
        BLOCK_N = max(BLOCK_N, 16)
        BLOCK_K = max(BLOCK_K, 16)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        if self.has_bias:
            _linear_relu_kernel[grid](
                x, weight, bias, out,
                M, N, K,
                HAS_BIAS=True,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
            )
        else:
            # Pass weight as dummy bias pointer (won't be dereferenced)
            _linear_relu_kernel[grid](
                x, weight, weight, out,
                M, N, K,
                HAS_BIAS=False,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
            )

        return out
