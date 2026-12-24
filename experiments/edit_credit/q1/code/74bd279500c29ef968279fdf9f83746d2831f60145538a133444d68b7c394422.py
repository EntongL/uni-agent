import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_abs_kernel(idx_ptr, weight_ptr, out_ptr,
                      seq_len, emb_dim,
                      BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    idx = tl.load(idx_ptr + row)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < emb_dim
    w = tl.load(weight_ptr + idx * emb_dim + offs, mask=mask)
    tl.store(out_ptr + row * emb_dim + offs, tl.abs(w), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.emb_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        seq_len = x.shape[0]
        emb_dim = self.emb_dim
        out = torch.empty((seq_len, emb_dim), dtype=weight.dtype, device=weight.device)
        BLOCK = 64
        grid = (seq_len, triton.cdiv(emb_dim, BLOCK))
        _embed_abs_kernel[grid](x, weight, out, seq_len, emb_dim, BLOCK=BLOCK)
        return out
