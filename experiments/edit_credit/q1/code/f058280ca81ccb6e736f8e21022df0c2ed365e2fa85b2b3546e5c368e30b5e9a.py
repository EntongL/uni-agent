import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_prod_kernel(embed_ptr, idx_ptr, out_ptr, embedding_dim,
                           BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    vals = tl.load(embed_ptr + idx * embedding_dim + cols, mask=mask, other=1.0)
    result = tl.prod(vals, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self._embedding_dim = embedding_dim

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_DIM = triton.next_power_of_2(self._embedding_dim)
        _embedding_prod_kernel[(x.shape[0],)](
            self.embedding.weight, x, out, self._embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
