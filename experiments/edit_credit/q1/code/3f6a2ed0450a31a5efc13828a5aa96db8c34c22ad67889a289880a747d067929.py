import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, N, K,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Fused: y[b] = mean over n of selu( x @ W^T + b )
    #   W: (N, K)  x: (B, K)  b: (N,)  out: (B,)
    pid_b = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BLOCK_K):
        x_ptrs = x_ptr + pid_b * K + (k0 + offs_k)[None, :]
        w_ptrs = w_ptr + (offs_n[:, None] * K) + (k0 + offs_k)[None, :]
        x_tile = tl.load(x_ptrs)
        w_tile = tl.load(w_ptrs)
        acc += tl.sum(x_tile * w_tile, axis=1)

    b_tile = tl.load(b_ptr + offs_n)
    y = acc + b_tile

    # SELU (default params)
    alpha = 1.6732632423543772848170429916717
    scale = 1.0507009873554804934193349852946
    exp_y = tl.exp(y)
    selu_y = scale * tl.maximum(alpha * exp_y - alpha, y)

    # mean over output features (pad lanes beyond N)
    mask = offs_n < N
    selu_y = tl.where(mask, selu_y, 0.0)
    mean_val = tl.sum(selu_y) / N

    out_ptrs = out_ptr + pid_b
    tl.store(out_ptrs, mean_val)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        B, K = x.shape
        N = self.out_features
        dev = x.device

        w = self.linear.weight
        b = self.linear.bias

        out = torch.empty((B,), device=dev, dtype=x.dtype)

        BLOCK_K = min(64, _next_pow2(K))
        BLOCK_N = min(128, _next_pow2(N))

        grid = (B,)
        _selu_linear_mean_kernel[grid](
            x, w, b, out,
            B, N, K,
            BLOCK_K=BLOCK_K,
            BLOCK_N=BLOCK_N,
        )
        return out
