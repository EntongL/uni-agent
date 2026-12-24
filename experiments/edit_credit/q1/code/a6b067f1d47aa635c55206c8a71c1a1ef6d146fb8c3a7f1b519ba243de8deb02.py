import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cosine_kernel(X, Y, Out,
                         clamp_min, clamp_max,
                         N, eps,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    y = tl.load(Y + row * N + offs, mask=mask, other=0.0)
    x = tl.clamp(x, clamp_min, clamp_max)
    dot = tl.sum(x * y)
    nx = tl.sqrt(tl.sum(x * x) + eps)
    ny = tl.sqrt(tl.sum(y * y) + eps)
    sim = dot / (nx * ny)
    tl.store(Out + row, sim)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, similarity_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.similarity_dim = similarity_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape[:-1], dtype=x.dtype, device=x.device)
        N = x.shape[-1]
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_cosine_kernel[(x.numel() // N,)](
            x, y, out,
            self.clamp_min, self.clamp_max,
            N, 1e-8,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
