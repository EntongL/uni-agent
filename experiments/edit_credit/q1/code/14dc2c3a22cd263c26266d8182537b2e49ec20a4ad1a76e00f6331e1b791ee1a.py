import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_clamp_kernel(X, Y, Out, N, E, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < E
    base = row * E
    x = tl.load(X + base + offs, mask=mask)
    y = tl.load(Y + base + offs, mask=mask)
    dot = tl.sum(x * y, axis=0)
    nx = tl.sqrt(tl.sum(x * x, axis=0))
    ny = tl.sqrt(tl.sum(y * y, axis=0))
    denom = nx * ny
    sim = dot / denom
    sim = tl.maximum(sim, 0.0)
    sim = tl.minimum(sim, 1.0)
    tl.store(Out + row, sim)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.shape[0]
        E = x.shape[1]
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(E)
        _cosine_clamp_kernel[(N,)](x, y, out, N, E, BLOCK_SIZE=BLOCK_SIZE)
        return out
