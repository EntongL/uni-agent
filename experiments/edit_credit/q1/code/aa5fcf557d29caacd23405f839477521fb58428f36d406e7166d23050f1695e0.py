import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(
    weight_ptr,
    add_value_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    seq_len,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)

    batch = row // seq_len
    seq = row % seq_len
    idx_off = batch * seq_len + seq
    idx = tl.load(indices_ptr + idx_off)

    offs = col_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    emb = tl.load(weight_ptr + idx * embedding_dim + offs)
    addv = tl.load(add_value_ptr + offs)
    tl.store(out_ptr + row * embedding_dim + offs, emb + addv)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.add_value_shape = tuple(add_value_shape)
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        batch_size, seq_len, embedding_dim = x.shape
        out = torch.empty((batch_size, seq_len, embedding_dim),
                          device=x.device, dtype=x.dtype)
        weight = self.embedding.weight
        add_value = self.add_value
        BLOCK_SIZE = 128
        grid = (batch_size * seq_len, triton.cdiv(embedding_dim, BLOCK_SIZE))
        _embedding_add_kernel[grid](
            weight, add_value, indices, out,
            embedding_dim, seq_len,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
