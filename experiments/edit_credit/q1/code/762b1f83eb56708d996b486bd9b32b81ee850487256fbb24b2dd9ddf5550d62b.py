import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_exp_clip_kernel(
    X, W, B, Y,
    K: tl.constexpr, N: tl.constexpr,
    exp_scale, clip_value,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)

    offs_m = tl.arange(0, BLOCK_M)          # M == BLOCK_M (full M in one block)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]      # (BLOCK_M, BLOCK_K)
    w_ptrs = W + offs_k[:, None] + offs_n[None, :] * K      # (BLOCK_K, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _k in tl.static_range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs)
        w_tile = tl.load(w_ptrs)
        acc = tl.dot(x_tile, w_tile, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b_tile = tl.load(B + offs_n)
    acc += b_tile[None, :]

    acc = tl.exp(acc * exp_scale)
    acc = tl.minimum(acc, clip_value)
    acc = tl.maximum(acc, 0.0)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clip_value, exp_scale):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features
        self.clip_value = clip_value
        self.exp_scale = exp_scale

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        W = self.linear.weight  # (N, K) contiguous row-major
        B = self.linear.bias    # (N,)

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 64

        grid = (triton.cdiv(N, BLOCK_N),)
        _linear_exp_clip_kernel[grid](
            x, W, B, y,
            K=K, N=N,
            exp_scale=self.exp_scale, clip_value=self.clip_value,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return y
