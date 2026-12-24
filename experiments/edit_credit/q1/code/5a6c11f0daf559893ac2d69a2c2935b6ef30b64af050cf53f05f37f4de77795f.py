import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    X, W, B, Y,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    x_ptrs = X + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    if EVEN_K:
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            x_tile = tl.load(x_ptrs)
            w_tile = tl.load(w_ptrs)
            acc += tl.dot(x_tile, w_tile)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
    else:
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            k_offset = _ * BLOCK_K
            k_mask = (k_offset + rk) < K
            x_tile = tl.load(x_ptrs, mask=k_mask[None, :], other=0.0)
            w_tile = tl.load(w_ptrs, mask=k_mask[:, None], other=0.0)
            acc += tl.dot(x_tile, w_tile)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

    # Load bias
    b_tile = tl.load(B + rn)
    acc += b_tile[None, :]

    # ReLU
    acc = tl.maximum(acc, 0)

    y_ptrs = Y + rm[:, None] * N + rn[None, :]
    tl.store(y_ptrs, acc)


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
        B = self.linear.bias    # (N,)

        x_2d = x.reshape(M, K)
        Y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 128
        BLOCK_K = 128
        EVEN_K = (K % BLOCK_K == 0)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_relu_kernel[grid](
            x_2d, W, B, Y,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            EVEN_K=EVEN_K,
        )

        return Y.reshape(x_orig.shape[:-1] + (N,))
