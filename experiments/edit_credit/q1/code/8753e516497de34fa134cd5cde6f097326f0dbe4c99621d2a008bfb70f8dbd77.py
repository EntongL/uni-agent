import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cast_kernel(X, IDX, clamp_min, clamp_max, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.clamp(x, clamp_min, clamp_max)
    idx = y.to(tl.int64)
    tl.store(IDX + offs, idx, mask=mask)


@triton.jit
def _embed_lookup_kernel(IDX, W, OUT, D, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    idx = tl.load(IDX + offs)
    vals = tl.load(W + idx * D + offs)
    tl.store(OUT + offs, vals, mask=mask)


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
        M = x.shape[0]
        D = x.numel()
        device = x.device
        idx = torch.empty((D,), dtype=torch.long, device=device)
        out = torch.empty((M, self.embedding_dim), dtype=x.dtype, device=device)

        BLOCK = 128
        grid1 = (triton.cdiv(D, BLOCK),)
        _clamp_cast_kernel[grid1](x, idx, self.clamp_min, self.clamp_max, D, BLOCK_SIZE=BLOCK)

        grid2 = (triton.cdiv(D, BLOCK),)
        _embed_lookup_kernel[grid2](idx, self.embedding.weight, out, D, BLOCK_SIZE=BLOCK)

        return out
