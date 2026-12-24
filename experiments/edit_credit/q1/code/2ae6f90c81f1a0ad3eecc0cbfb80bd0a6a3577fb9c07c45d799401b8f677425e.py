import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    X, W, B, Out,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x_ptrs = X + (offs_m[:, None] * K) + offs_k[None, :]
        w_ptrs = W + (offs_k[:, None] * N) + offs_n[None, :]
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    result = acc + bias[None, :]

    out_ptrs = Out + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x2 = x.reshape(-1, self.in_features)
        M = x2.shape[0]
        N = self.out_features
        K = self.in_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (M // BLOCK_M, N // BLOCK_N)
        _linear_kernel[grid](
            x2, self.linear.weight, self.bias, out,
            M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, K=K,
        )
        return [x.clone(), out]
