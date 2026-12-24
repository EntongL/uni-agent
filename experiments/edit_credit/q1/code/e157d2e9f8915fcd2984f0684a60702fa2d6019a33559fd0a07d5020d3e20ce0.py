import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    weight_ptr,   # (num_embeddings, embedding_dim)
    x_ptr,        # (batch_size, sequence_length) - token ids
    indices_ptr,  # (batch_size, index_dim)
    out_ptr,      # (batch_size, index_dim, embedding_dim)
    seq_len,      # sequence_length
    index_dim,    # index_dim
    embedding_dim,
    D_BLOCK_SIZE: tl.constexpr,
):
    pid_bk = tl.program_id(0)
    pid_d = tl.program_id(1)

    B = tl.num_programs(0) // index_dim
    b = pid_bk // index_dim
    k = pid_bk % index_dim

    # Load the sequence position index
    idx_val = tl.load(indices_ptr + b * index_dim + k)

    # Load the token id at that position
    token_id = tl.load(x_ptr + b * seq_len + idx_val)

    # Compute d offsets
    d_offsets = pid_d * D_BLOCK_SIZE + tl.arange(0, D_BLOCK_SIZE)
    d_mask = d_offsets < embedding_dim

    # Load embedding row for this token
    emb_vals = tl.load(weight_ptr + token_id * embedding_dim + d_offsets, mask=d_mask)

    # Store to output
    out_off = (b * index_dim + k) * embedding_dim + d_offsets
    tl.store(out_ptr + out_off, emb_vals, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings

    def forward(self, x, indices):
        batch_size, seq_len = x.shape
        index_dim = self.index_dim
        embedding_dim = self.embedding_dim

        out = torch.empty((batch_size, index_dim, embedding_dim),
                          device=x.device, dtype=self.embedding.weight.dtype)

        weight = self.embedding.weight  # (num_embeddings, embedding_dim)

        D_BLOCK_SIZE = 256
        num_d_blocks = triton.cdiv(embedding_dim, D_BLOCK_SIZE)
        grid = (batch_size * index_dim, num_d_blocks)

        _embedding_gather_kernel[grid](
            weight, x, indices, out,
            seq_len, index_dim, embedding_dim,
            D_BLOCK_SIZE=D_BLOCK_SIZE,
        )

        return out
