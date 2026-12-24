import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_probe(X, Out, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    base = row * N * K
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
    x = tl.load(X + base + offs_n[:, None] * K + offs_k[None, :], mask=mask, other=float('-inf'))
    x_max = tl.max(x, 1)
    e = tl.exp(x - x_max[None, :])
    s = tl.sum(e, 1)
    out = e / s[:, None]
    tl.store(Out + base + offs_n[:, None] * K + offs_k[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        N, K = x.shape[-2], x.shape[-1]
        rows = x.numel() // (N * K)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)
        _softmax_probe[(rows,)](x, out, N, K, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
