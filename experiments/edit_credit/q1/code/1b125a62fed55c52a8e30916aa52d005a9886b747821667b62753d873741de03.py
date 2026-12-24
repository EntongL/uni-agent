import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_prod_kernel(weight_ptr, idx_ptr, out_ptr,
                           EMBEDDING_DIM: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.load(idx_ptr + pid)
    base = weight_ptr + idx * EMBEDDING_DIM
    # Sequentially load and multiply each element using static unroll
    acc = tl.full((1,), 1.0, dtype=tl.float32)
    for i in tl.static_range(EMBEDDING_DIM):
        val = tl.load(base + i)
        acc = acc * val
    tl.store(out_ptr + pid, tl.sum(acc))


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
        _embedding_prod_kernel[(batch_size,)](weight, x, out,
                                              EMBEDDING_DIM=embedding_dim)
        return out
