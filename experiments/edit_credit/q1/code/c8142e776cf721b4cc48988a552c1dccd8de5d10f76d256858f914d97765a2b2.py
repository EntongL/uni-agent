import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(weight_ptr, indices_ptr, add_ptr, out_ptr,
                          num_embeddings, embedding_dim, total_rows,
                          BLOCK_ROWS: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_ROWS
    row_off = rows + tl.arange(0, BLOCK_ROWS)
    d = tl.arange(0, BLOCK_D)

    row_mask = row_off < total_rows
    row_safe = tl.where(row_mask, row_off, 0)
    idx = tl.load(indices_ptr + row_safe, mask=row_mask, other=0)
    idx = tl.minimum(idx, num_embeddings - 1)

    w_ptr = weight_ptr + idx[:, None] * embedding_dim + d[None, :]
    w = tl.load(w_ptr, mask=row_mask[:, None], other=0.0)
    add = tl.load(add_ptr + d)
    out = w + add[None, :]
    tl.store(out_ptr + row_off[:, None] * embedding_dim + d[None, :], out,
             mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        weight = self.embedding.weight
        add_value = self.add_value
        batch_size, seq_len = indices.shape
        embedding_dim = self.embedding_dim
        total_rows = batch_size * seq_len

        out = torch.empty((batch_size, seq_len, embedding_dim),
                          device=weight.device, dtype=weight.dtype)

        BLOCK_D = triton.next_power_of_2(embedding_dim)
        BLOCK_ROWS = 8
        total_progs = (total_rows + BLOCK_ROWS - 1) // BLOCK_ROWS
        _embedding_add_kernel[(total_progs,)](
            weight, indices, add_value, out,
            self.num_embeddings, embedding_dim, total_rows,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_D=BLOCK_D,
        )
        return out
