import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_prod_kernel(weight_ptr, idx_ptr, out_ptr, embedding_dim):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    base = weight_ptr + idx * embedding_dim
    acc = tl.full((), 1.0, tl.float32)
    for d in range(embedding_dim):
        acc = acc * tl.load(base + d)
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        n_rows = x.shape[0]
        out = torch.empty((n_rows,), device=x.device, dtype=weight.dtype)
        _embed_prod_kernel[(n_rows,)](weight, x, out, self._embedding_dim)
        return out
