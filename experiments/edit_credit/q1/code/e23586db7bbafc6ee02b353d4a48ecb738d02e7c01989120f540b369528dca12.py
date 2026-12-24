import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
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

    # x is (M, K), w is (N, K) -- we compute x @ w^T + b
    # x_ptr + m*K + k
    # w_ptr + n*K + k

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)

    x_base = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_base = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    for _ in range(0, K, BLOCK_K):
        mask_k = offs_k < K
        x_mask = mask_m[:, None] & mask_k[None, :]
        w_mask = mask_n[None, :] & mask_k[:, None]

        x_tile = tl.load(x_base, mask=x_mask, other=0.0)
        w_tile = tl.load(w_base, mask=w_mask, other=0.0)

        acc += tl.dot(x_tile, w_tile)

        x_base += BLOCK_K
        w_base += BLOCK_K
        offs_k += BLOCK_K

    # Load bias
    b_mask = offs_n < N
    b_tile = tl.load(b_ptr + offs_n, mask=b_mask, other=0.0)
    acc += b_tile[None, :]

    # ReLU
    acc = tl.maximum(acc, 0.0)

    out_mask = mask_m[:, None] & mask_n[None, :]
    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = nn.Linear(in_features, out_features, bias)

    def forward(self, x):
        x_orig = x
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        w = self.linear.weight  # (N, K)
        b = self.linear.bias if self.has_bias else None

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        if b is not None:
            _linear_relu_kernel[grid](
                x, w, b, out,
                M, N, K,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
            )
        else:
            # Use a zero bias tensor if no bias
            b_zero = torch.zeros(1, device=x.device, dtype=x.dtype)
            _linear_relu_kernel[grid](
                x, w, b_zero, out,
                M, N, K,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
            )

        return out
