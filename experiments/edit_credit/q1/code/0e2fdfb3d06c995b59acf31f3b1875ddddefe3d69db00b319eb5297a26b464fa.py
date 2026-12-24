import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(
    weight_ptr,
    indices_ptr,
    add_value_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)

    # row-major (batch, seq) -> flat token index; indices is 2D (batch, seq)
    idx = tl.load(indices_ptr + row)

    offs = tl.arange(0, BLOCK_SIZE)
    vals = tl.load(weight_ptr + idx * embedding_dim + col * BLOCK_SIZE + offs)
    addv = tl.load(add_value_ptr + col * BLOCK_SIZE + offs)

    tl.store(out_ptr + row * embedding_dim + col * BLOCK_SIZE + offs, vals + addv)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        batch_size, n_seq = indices.shape
        emb_dim = self.embedding_dim
        out = torch.empty((batch_size, n_seq, emb_dim), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 64
        grid = (batch_size * n_seq, triton.cdiv(emb_dim, BLOCK_SIZE))
        _emb_add_kernel[grid](
            self.embedding.weight, indices, self.add_value, out,
            emb_dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
