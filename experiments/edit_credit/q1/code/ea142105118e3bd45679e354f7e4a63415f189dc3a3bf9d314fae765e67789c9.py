import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_prod_kernel(weight_ptr, idx_ptr, out_ptr,
                       embedding_dim,
                       BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    d_offs = tl.arange(0, BLOCK_D)
    mask = d_offs < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + d_offs, mask=mask, other=1.0)
    prod = tl.prod(vals, 0)
    tl.store(out_ptr + row, prod)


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
        BLOCK_D = triton.next_power_of_2(self._embedding_dim)
        _embed_prod_kernel[(n_rows,)](weight, x, out, self._embedding_dim, BLOCK_D=BLOCK_D)
        return out
