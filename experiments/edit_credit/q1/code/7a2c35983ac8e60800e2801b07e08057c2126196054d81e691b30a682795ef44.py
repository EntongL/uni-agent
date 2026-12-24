import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_prod_kernel(emb_ptr, idx_ptr, out_ptr,
                           embedding_dim):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    base = emb_ptr + idx * embedding_dim
    acc = tl.load(base + 0)
    for d in tl.range(1, embedding_dim):
        v = tl.load(base + d)
        acc = acc * v
    tl.store(out_ptr + row, acc)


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
        _embedding_prod_kernel[(x.shape[0],)](
            emb, x, out, self.embedding_dim)
        return out
