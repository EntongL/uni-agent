import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_clamp_kernel(X, Y, Out,
                         E,  # embedding dim
                         BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    xp = X + row * E + offs
    yp = Y + row * E + offs
    x = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(yp, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(x * y)
    nx = tl.sqrt(tl.sum(x * x))
    ny = tl.sqrt(tl.sum(y * y))
    denom = nx * ny
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    sim = tl.maximum(sim, 0.0)
    sim = tl.minimum(sim, 1.0)
    out_p = Out + row
    tl.store(out_p, sim)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        R = x.shape[0]
        E = self.embedding_dim
        out = torch.empty((R,), device=x.device, dtype=torch.float32)
        BLOCK_E = triton.next_power_of_2(E)
        _cosine_clamp_kernel[(R,)](x, y, out, E, BLOCK_E=BLOCK_E)
        return out


def get_inputs():
    embedding_dim = 128
    x = torch.randn(64, embedding_dim)
    y = torch.randn(64, embedding_dim)
    return [x, y]


def get_init_inputs():
    return [128]
