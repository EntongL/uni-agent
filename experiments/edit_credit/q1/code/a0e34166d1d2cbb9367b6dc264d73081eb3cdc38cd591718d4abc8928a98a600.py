import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_rsqrt_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    # F.normalize(x, p=2, dim=1)
    norm = tl.sqrt(tl.sum(x * x, axis=0) + 1e-12)
    y = x / norm
    # rsqrt(y.pow(2).sum(1) + 1e-12)
    r = tl.rsqrt(tl.sum(y * y, axis=0) + 1e-12)
    tl.store(Out + row * N + cols, y * r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _normalize_rsqrt_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
