import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(embed_ptr, idx_ptr, out_ptr,
                          seq_len, dim,
                          BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim
    vals = tl.load(embed_ptr + idx * dim + offs, mask=mask)
    vals = tl.abs(vals)
    tl.store(out_ptr + row * dim + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        emb = self.embedding.weight
        dim = emb.shape[1]
        out = torch.empty((x.shape[0], dim), dtype=emb.dtype, device=emb.device)
        BLOCK_SIZE = triton.next_power_of_2(dim)
        _embedding_abs_kernel[(x.shape[0],)](emb, x, out, x.shape[0], dim,
                                             BLOCK_SIZE=BLOCK_SIZE)
        return out
