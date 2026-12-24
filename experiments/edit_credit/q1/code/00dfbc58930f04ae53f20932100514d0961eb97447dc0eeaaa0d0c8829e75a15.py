import torch
import torch.nn as nn
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _softmax_cos_kernel(X, Out,
                        N, K,
                        dim,
                        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    log2e = 1.4426950408889634

    if dim == 0:
        base = row * N
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
        x = tl.load(X + base + offs_n[:, None] * K + offs_k[None, :], mask=mask, other=float('-inf'))
        x_max = tl.max(x, 0)
        e = tl.exp2((x - x_max) * log2e)
        s = tl.sum(e, 0)
        out = e / s
        out = tl.cos(out)
        tl.store(Out + base + offs_n[:, None] * K + offs_k[None, :], out, mask=mask)
    else:
        base = row * N * K
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
        x = tl.load(X + base + offs_n[:, None] * K + offs_k[None, :], mask=mask, other=float('-inf'))
        x_max = tl.max(x, 1)
        e = tl.exp2((x - x_max[None, :]) * log2e)
        s = tl.sum(e, 1)
        out = e / s[:, None]
        out = tl.cos(out)
        tl.store(Out + base + offs_n[:, None] * K + offs_k[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        N, K = x.shape[-2], x.shape[-1]
        if x.dim() == 2:
            rows = x.shape[0]
        else:
            rows = x.numel() // (N * K)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)
        _softmax_cos_kernel[(rows,)](x, out, N, K, self.dim,
                                     BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
