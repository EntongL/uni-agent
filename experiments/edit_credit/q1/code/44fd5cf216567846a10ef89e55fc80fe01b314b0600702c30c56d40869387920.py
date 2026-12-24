import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_clamp_kernel(X, Y, Out,
                         M, N,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x_ptr = X + row * N + offs
    y_ptr = Y + row * N + offs
    x = tl.load(x_ptr, mask=mask, other=0.0)
    y = tl.load(y_ptr, mask=mask, other=0.0)
    dot = tl.sum(x * y)
    nx = tl.sqrt(tl.sum(x * x))
    ny = tl.sqrt(tl.sum(y * y))
    sim = dot / (nx * ny)
    sim = tl.maximum(sim, 0.0)
    sim = tl.minimum(sim, 1.0)
    tl.store(Out + row, sim)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cosine_clamp_kernel[(M,)](x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
