import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    X, W, B, Out,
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

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is (out_features, in_features) = (N, K), we need W.T so W[n, k]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    for _ in tl.range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w_tile = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(x_tile, w_tile)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    # Add bias
    bias_vals = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bias_vals[None, :]

    # ReLU
    acc = tl.maximum(acc, 0.0)

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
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

        W = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_relu_kernel[grid](
            x, W, b, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
