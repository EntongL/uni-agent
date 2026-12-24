import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_exp_clip_kernel(
    X, W, B, Y,
    M, N, K,
    exp_scale, clip_value,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # X is (M, K); W is (N, K); B is (N,)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W tile transposed to (BLOCK_K, BLOCK_N)
    w_ptrs = W + offs_k[:, None] + offs_n[None, :] * K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        kmask_k = offs_k < (K - _k * BLOCK_K)
        x_tile = tl.load(x_ptrs, mask=kmask_k[None, :], other=0.0)
        w_tile = tl.load(w_ptrs, mask=kmask_k[:, None], other=0.0)
        acc = tl.dot(x_tile, w_tile, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b_tile = tl.load(B + offs_n)
    acc += b_tile[None, :]

    acc = tl.exp(acc * exp_scale)
    acc = tl.minimum(acc, clip_value)
    acc = tl.maximum(acc, 0.0)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(y_ptrs, acc, mask=mask)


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
        M, K = x.shape
        N = self.out_features
        W = self.linear.weight  # (N, K)
        B = self.linear.bias    # (N,)

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 32)
        BLOCK_M = max(BLOCK_M, 16)
        BLOCK_N = 32
        BLOCK_K = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_exp_clip_kernel[grid](
            x, W, B, y,
            M, N, K,
            self.exp_scale, self.clip_value,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return y
