import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_prod_kernel(embed_ptr, idx_ptr, out_ptr, embedding_dim):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    result = tl.zeros((), dtype=embed_ptr.dtype.element_ty)
    for c in range(0, embedding_dim):
        result = result * tl.load(embed_ptr + idx * embedding_dim + c)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self._embedding_dim = embedding_dim

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=self.embedding.weight.dtype)
        _embedding_prod_kernel[(x.shape[0],)](
            self.embedding.weight, x, out, self._embedding_dim,
        )
        return out.reshape(-1)
