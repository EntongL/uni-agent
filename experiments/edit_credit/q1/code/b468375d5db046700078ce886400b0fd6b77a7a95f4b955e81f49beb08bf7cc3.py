import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(embedding_weight, add_value, indices, out,
                          embedding_dim, seq_length,
                          BLOCK_DIM: tl.constexpr):
    # each program handles one (batch, seq) position
    pos = tl.program_id(0)
    batch = pos // seq_length
    seq = pos % seq_length
    idx = tl.load(indices + pos)
    # load embedding row
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    emb = tl.load(embedding_weight + idx * embedding_dim + dim_offsets,
                  mask=mask, other=0.0)
    add = tl.load(add_value + dim_offsets, mask=mask, other=0.0)
    result = emb + add
    out_ptr = out + pos * embedding_dim + dim_offsets
    tl.store(out_ptr, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))
        self.embedding_dim = embedding_dim

    def forward(self, x, indices):
        out = torch.empty((indices.shape[0], indices.shape[1], self.embedding_dim),
                          device=indices.device, dtype=self.embedding.weight.dtype)
        batch_size = indices.shape[0]
        seq_length = indices.shape[1]
        grid = (batch_size * seq_length,)
        _embedding_add_kernel[grid](
            self.embedding.weight, self.add_value, indices, out,
            self.embedding_dim, seq_length,
            BLOCK_DIM=512,
        )
        return out
