import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_linear_kernel(X, W, Bias, Out,
                        M, K, N,
                        BLOCK_M: tl.constexpr,
                        BLOCK_K: tl.constexpr,
                        BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)

    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]
        x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
        w = tl.load(w_ptrs, mask=offs_k[:, None] < K, other=0.0)
        acc = tl.dot(x, w, acc)

    mask_m = offs_m < M
    res = tl.where(mask_m[:, None], acc, 0.0)

    # upper triangular mask on (M, N) output
    triu_mask = offs_m[:, None] <= offs_n[None, :]
    res = tl.where(triu_mask, res, 0.0)

    bias = tl.load(Bias + offs_n)
    res = res * bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_K = 32
        BLOCK_N = 64

        grid = (triton.cdiv(M, BLOCK_M),)
        _triu_linear_kernel[grid](
            x, self.weight, self.bias, out,
            M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N,
        )
        return out
