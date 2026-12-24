import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(embedding_weight, add_value, indices, out,
                          embedding_dim, batch_size, max_seq_length,
                          BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (batch, seq) element
    idx = indices[pid]
    # load embedding row
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    emb = tl.load(embedding_weight + idx * embedding_dim + dim_offsets,
                  mask=mask, other=0.0)
    add = tl.load(add_value + dim_offsets, mask=mask, other=0.0)
    result = emb + add
    out_offset = pid * embedding_dim + dim_offsets
    tl.store(out + out_offset, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        batch_size = indices.shape[0]
        max_seq_length = indices.shape[1]
        embedding_dim = self.embedding.weight.shape[1]
        out = torch.empty((batch_size, max_seq_length, embedding_dim),
                          device=indices.device, dtype=self.embedding.weight.dtype)
        BLOCK_DIM = 512
        grid = (batch_size * max_seq_length,)
        _embedding_add_kernel[grid](
            self.embedding.weight, self.add_value, indices, out,
            embedding_dim, batch_size, max_seq_length,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
