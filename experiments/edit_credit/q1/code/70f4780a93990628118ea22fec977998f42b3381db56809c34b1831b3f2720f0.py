import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(W, IDX, TARGET, OUT, D, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    valid = offs < N
    b = offs // D
    d = offs % D
    # gather the embedding row for this (batch, dim) element
    idx = tl.load(IDX + b, mask=valid, other=0)
    emb = tl.load(W + idx * D + d, mask=valid, other=0.0)
    tgt = tl.load(TARGET + offs, mask=valid, other=0.0)
    diff = emb - tgt
    tl.store(OUT + offs, diff * diff, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)
        self.embedding_dim = embedding_dim

    def forward(self, x, target):
        W = self.embedding.weight
        B, D = x.shape[0], self.embedding_dim
        N = B * D
        sq = torch.empty(N, device=x.device, dtype=W.dtype)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _embedding_mse_kernel[grid](W, x, target, sq, D, N, BLOCK_SIZE=BLOCK_SIZE)
        return sq.mean()
