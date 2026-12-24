import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(embedding_ptr, indices_ptr, add_value_ptr, out_ptr,
                    embedding_dim,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    emb = tl.load(embedding_ptr + idx * embedding_dim + offs, mask=mask)
    add = tl.load(add_value_ptr + offs, mask=mask)
    out = emb + add
    tl.store(out_ptr + row * embedding_dim + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        embedding_dim = self.embedding.weight.shape[1]
        rows = indices.numel()
        out = torch.empty((rows, embedding_dim), dtype=self.embedding.weight.dtype,
                          device=indices.device)
        idx_flat = indices.reshape(rows)
        BLOCK_SIZE = triton.next_power_of_2(embedding_dim)
        _emb_add_kernel[(rows,)](
            self.embedding.weight, idx_flat, self.add_value, out,
            embedding_dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(indices.shape + (embedding_dim,))
