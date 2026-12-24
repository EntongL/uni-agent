import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(embed_ptr, idx_ptr, out_ptr,
                          embedding_dim,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    col = pid * BLOCK + tl.arange(0, BLOCK)
    mask = col < embedding_dim
    idx = tl.load(idx_ptr + pid)
    base = idx.to(tl.int64) * embedding_dim
    val = tl.load(embed_ptr + base + col, mask=mask)
    # |v| = 2^(log2(v^2)/2); avoids constants and broken sqrt/abs/where paths.
    val = tl.exp2(tl.log2(val * val) * tl.full((), 0.5, tl.float32))
    tl.store(out_ptr + pid * embedding_dim + col, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        embed = self.embedding.weight
        x = x.reshape(-1)
        seq_len = x.numel()
        embedding_dim = self.embedding_dim
        out = torch.empty((seq_len, embedding_dim),
                          dtype=embed.dtype, device=embed.device)
        BLOCK = 64
        grid = (triton.cdiv(embedding_dim, BLOCK),)
        _embedding_abs_kernel[grid](embed, x, out, embedding_dim,
                                    BLOCK=BLOCK)
        return out
