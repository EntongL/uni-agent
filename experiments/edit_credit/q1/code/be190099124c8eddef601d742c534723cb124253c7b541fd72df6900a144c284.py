import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cast_kernel(X, Out, CLAMP_MIN, CLAMP_MAX, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.minimum(tl.maximum(x, CLAMP_MIN), CLAMP_MAX)
    idx = y.to(tl.int32)
    tl.store(Out + offs, idx, mask=mask)


@triton.jit
def _embedding_kernel(Idx, W, Out, EMBEDDING_DIM, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    idx = tl.load(Idx + offs, mask=mask, other=0)
    cols = tl.arange(0, EMBEDDING_DIM)
    w = tl.load(W + idx[:, None] * EMBEDDING_DIM + cols[None, :],
                mask=mask[:, None], other=0.0)
    tl.store(Out + offs[:, None] * EMBEDDING_DIM + cols[None, :], w,
             mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        out = torch.empty((x.shape[0], x.shape[1], self.embedding_dim),
                          dtype=self.embedding.weight.dtype, device=x.device)
        n = x.numel()
        block = 256
        grid1 = (triton.cdiv(n, block),)
        idx = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        _clamp_cast_kernel[grid1](x, idx, self.clamp_min, self.clamp_max, n,
                                  BLOCK=block)
        grid2 = (triton.cdiv(n, block),)
        _embedding_kernel[grid2](idx, self.embedding.weight, out,
                                 self.embedding_dim, n, BLOCK=block)
        return out
