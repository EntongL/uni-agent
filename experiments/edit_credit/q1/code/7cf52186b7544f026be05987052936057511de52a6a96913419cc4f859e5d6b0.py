import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    X, W, B, Y,
    M, N, K,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # X is (M, K), W is (N, K)
    # We compute Y = X @ W.T + B, then ReLU
    # x_tile: (BLOCK_M, BLOCK_K) from X
    # w_tile: (BLOCK_K, BLOCK_N) from W.T (i.e., W[n,k] accessed as W.T[k,n])
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K) row-major. W[n, k] is at W + n * K + k
    # We want W.T[k, n] = W[n, k], so w_tile[i, j] = W[offs_n[j], offs_k[i]]
    w_ptrs = W + offs_k[:, None] + offs_n[None, :] * K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    for _ in range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs)  # (BLOCK_M, BLOCK_K)
        w_tile = tl.load(w_ptrs)  # (BLOCK_K, BLOCK_N)
        acc = tl.dot(x_tile, w_tile, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K  # next k slice: W[n, k+BLOCK_K] is at W + n*K + k+BLOCK_K, so offset += BLOCK_K

    if HAS_BIAS:
        bias_vals = tl.load(B + offs_n)  # (BLOCK_N,)
        acc += bias_vals[None, :]

    acc = tl.maximum(acc, 0)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = nn.Linear(in_features, out_features, bias)

    def forward(self, x):
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        W = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,) or None

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_relu_kernel[grid](
            x, W, b if self.has_bias else W, y,
            M, N, K,
            HAS_BIAS=self.has_bias,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return y
