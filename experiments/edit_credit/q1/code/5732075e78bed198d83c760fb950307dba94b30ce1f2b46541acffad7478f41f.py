import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embed_kernel(X, W, OUT, D, D_EMB, clamp_min, clamp_max, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    x = tl.load(X + offs, mask=mask)
    y = tl.clamp(x, clamp_min, clamp_max)
    idx = y.to(tl.int64)
    d = offs % D_EMB
    vals = tl.load(W + idx * D_EMB + d, mask=mask)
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
        out = torch.empty((D,), dtype=x.dtype, device=device)

        BLOCK = 128
        grid = (triton.cdiv(D, BLOCK),)
        _clamp_embed_kernel[grid](x, self.embedding.weight, out, D,
                                  self.embedding_dim, self.clamp_min, self.clamp_max,
                                  BLOCK_SIZE=BLOCK)

        return out
