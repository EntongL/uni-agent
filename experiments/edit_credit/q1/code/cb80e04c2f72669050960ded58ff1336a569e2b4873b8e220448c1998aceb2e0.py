import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_prod_kernel(weight_ptr, idx_ptr, out_ptr,
                           embedding_dim,
                           BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.load(idx_ptr + pid)
    # load the row weight[idx, 0:embedding_dim]
    offs = tl.arange(0, BLOCK_E)
    mask = offs < embedding_dim
    row = tl.load(weight_ptr + idx * embedding_dim + offs, mask=mask)
    # product reduction
    prod = tl.prod(row, axis=0)
    tl.store(out_ptr + pid, prod)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        batch_size = x.shape[0]
        embedding_dim = self._embedding_dim
        out = torch.empty((batch_size,), device=x.device, dtype=weight.dtype)
        # next power of 2 for embedding_dim
        BLOCK_E = triton.next_power_of_2(embedding_dim)
        _embedding_prod_kernel[(batch_size,)](weight, x, out, embedding_dim, BLOCK_E=BLOCK_E)
        return out
