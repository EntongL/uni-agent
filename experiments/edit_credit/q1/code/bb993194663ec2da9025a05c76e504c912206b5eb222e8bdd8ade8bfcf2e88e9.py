import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_rsqrt_kernel(X, Out, N, EMBED, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < EMBED
    x = tl.load(X + row * EMBED + offs, mask=mask, other=0.0)
    ss = tl.sum(x * x, axis=0)
    # F.normalize: x / sqrt(sum(x^2))
    xn = x * tl.rsqrt(ss)
    # sum of squared normalized along dim 1 -> 1 per row
    ss2 = tl.sum(xn * xn, axis=0)
    scale = tl.rsqrt(ss2 + 1e-12)
    tl.store(Out + row, scale)


class ModelNew(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x):
        N = x.shape[0]
        EMBED = x.shape[1]
        out = torch.empty(N, 1, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(EMBED)
        _normalize_rsqrt_kernel[(N,)](x, out, N, EMBED, BLOCK=BLOCK)
        return out
