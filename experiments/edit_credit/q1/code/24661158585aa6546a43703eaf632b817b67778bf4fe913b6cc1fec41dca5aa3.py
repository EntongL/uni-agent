import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_block_kernel(W, IDX, TARGET, PARTIAL, D, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    valid = offs < N
    b = offs // D
    d = offs % D
    # gather the embedding value for this (batch, dim) element
    idx = tl.load(IDX + b, mask=valid, other=0)
    emb = tl.load(W + idx * D + d, mask=valid, other=0.0)
    tgt = tl.load(TARGET + offs, mask=valid, other=0.0)
    diff = emb - tgt
    s = tl.sum(tl.where(valid, diff * diff, 0.0))
    tl.atomic_add(PARTIAL, s)


@triton.jit
def _finalize_kernel(PARTIAL, OUT, INV_N):
    total = tl.load(PARTIAL)
    tl.store(OUT, total * INV_N)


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
        out = torch.empty((), device=x.device, dtype=W.dtype)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        partial = torch.zeros((), device=x.device, dtype=W.dtype)
        _mse_block_kernel[grid](W, x, target, partial, D, N, BLOCK_SIZE=BLOCK_SIZE)
        _finalize_kernel[(1,)](partial, out, N, 1.0 / N)
        return out
