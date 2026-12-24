import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_prod_kernel(emb_ptr, idx_ptr, out_ptr,
                           embedding_dim,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    vals = tl.load(emb_ptr + idx * embedding_dim + offs, mask=mask, other=1.0)
    prod = tl.prod(vals, axis=0)
    tl.store(out_ptr + row, prod)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        emb = self.embedding.weight
        x = x.contiguous()
        out = torch.empty((x.shape[0],), device=x.device, dtype=emb.dtype)
        BLOCK_SIZE = triton.next_power_of_2(self.embedding_dim)
        _embedding_prod_kernel[(x.shape[0],)](
            emb, x, out, self.embedding_dim, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
