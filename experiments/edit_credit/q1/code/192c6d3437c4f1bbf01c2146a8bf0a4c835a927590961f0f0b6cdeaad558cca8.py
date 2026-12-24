import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_rsqrt_kernel(X, Out, N, EPS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    # step 1: F.normalize p=2 along dim 1
    s = tl.sum(x * x)
    y = x * tl.rsqrt(s + EPS)
    # step 2: rsqrt of sum of squares of y
    s2 = tl.sum(y * y)
    out = y * tl.rsqrt(s2 + EPS)
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK = 256
        grid = (rows,)
        _normalize_rsqrt_kernel[grid](x, out, cols, 1e-12, BLOCK=BLOCK)
        return out
