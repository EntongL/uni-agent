import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(weight, add_value, indices, out,
                          embedding_dim, seq_length,
                          BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    # row indexes into (batch_size * seq_length)
    # indices is (batch_size, seq_length)
    idx = tl.load(indices + row)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    emb = tl.load(weight + idx * embedding_dim + dim_offsets, mask=mask, other=0.0)
    addv = tl.load(add_value + dim_offsets, mask=mask, other=0.0)
    result = emb + addv
    tl.store(out + row * embedding_dim + dim_offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))
        self.embedding_dim = embedding_dim

    def forward(self, x, indices):
        out = torch.empty((indices.shape[0], indices.shape[1], self.embedding_dim),
                          device=indices.device, dtype=self.embedding.weight.dtype)
        total_rows = indices.shape[0] * indices.shape[1]
        BLOCK_DIM = 512
        _embedding_add_kernel[(total_rows,)](
            self.embedding.weight, self.add_value, indices, out,
            self.embedding_dim, indices.shape[1],
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
