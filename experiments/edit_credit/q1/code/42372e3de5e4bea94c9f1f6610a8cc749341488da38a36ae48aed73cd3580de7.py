import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embed_kernel(X, W, OUT, D_IN, E, clamp_min, clamp_max, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs // (D_IN * E)
    r = offs % (D_IN * E)
    k = r // E
    d = r % E
    x = tl.load(X + m * D_IN + k)
    y = tl.clamp(x, clamp_min, clamp_max)
    idx = y.to(tl.int64)
    vals = tl.load(W + idx * E + d)
    tl.store(OUT + offs, vals)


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
        M, D_IN = x.shape
        E = self.embedding_dim
        device = x.device
        out = torch.empty((M * D_IN * E,), dtype=x.dtype, device=device)

        BLOCK = 128
        grid = (triton.cdiv(M * D_IN * E, BLOCK),)
        _clamp_embed_kernel[grid](x, self.embedding.weight, out, D_IN, E,
                                  self.clamp_min, self.clamp_max, BLOCK_SIZE=BLOCK)

        return out
