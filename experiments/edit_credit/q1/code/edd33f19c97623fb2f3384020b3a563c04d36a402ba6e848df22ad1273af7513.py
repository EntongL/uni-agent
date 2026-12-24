import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_gather_kernel(X, W, OUT, M, N, clamp_min, clamp_max, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * N
    i = offs // N
    j = offs % N
    x = tl.load(X + i, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    idx = x.to(tl.int64)
    w = tl.load(W + idx * N + j, mask=mask, other=0.0)
    tl.store(OUT + offs, w, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        M = x.numel()
        N = self.embedding_dim
        w = self.embedding.weight
        out = torch.empty(M, N, dtype=w.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _clamp_gather_kernel[grid](
            x, w, out, M, N,
            self.clamp_min, self.clamp_max,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
