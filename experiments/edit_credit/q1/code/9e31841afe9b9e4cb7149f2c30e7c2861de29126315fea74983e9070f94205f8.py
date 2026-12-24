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
    x2 = x * x
    ss = tl.sum(x2, axis=0)
    # normalize by sqrt(ss)
    norm = tl.rsqrt(ss + 1e-12)
    xn = x * norm
    # rsqrt of sum of squared normalized
    ss2 = tl.sum(xn * xn, axis=0)
    scale = tl.rsqrt(ss2 + 1e-12)
    out = xn * scale
    tl.store(Out + row * EMBED + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[0]
        EMBED = x.shape[1]
        BLOCK = triton.next_power_of_2(EMBED)
        _normalize_rsqrt_kernel[(N,)](x, out, N, EMBED, BLOCK=BLOCK)
        return out
