import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(X, W, Out, CLAMP_MIN, CLAMP_MAX, N,
                            EMBEDDING_DIM: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.minimum(tl.maximum(x, CLAMP_MIN), CLAMP_MAX)
    idx = y.to(tl.int32)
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
        grid = (triton.cdiv(n, block),)
        _clamp_embedding_kernel[grid](x, self.embedding.weight, out,
                                      self.clamp_min, self.clamp_max, n,
                                      EMBEDDING_DIM=self.embedding_dim,
                                      BLOCK=block)
        return out
