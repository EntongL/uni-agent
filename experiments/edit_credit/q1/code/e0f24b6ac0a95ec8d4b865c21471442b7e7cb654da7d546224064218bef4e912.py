import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(emb_ptr, idx_ptr, out_ptr,
                           embedding_dim,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    # Load the index for this row
    idx = tl.load(idx_ptr + row)
    # Load embedding row: emb_ptr[idx * embedding_dim + col]
    emb_vals = tl.load(emb_ptr + idx * embedding_dim + col_offsets)
    # Apply tanh via exp for better precision match with torch.tanh
    e2x = tl.exp(2.0 * emb_vals)
    result = (e2x - 1.0) / (e2x + 1.0)
    # Store to output
    tl.store(out_ptr + row * embedding_dim + col_offsets, result)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        num_rows = x_flat.shape[0]
        emb_dim = self.embedding_dim
        # Next power of 2 for BLOCK_SIZE
        BLOCK_SIZE = triton.next_power_of_2(emb_dim)
        out = torch.empty((num_rows, emb_dim), device=x.device, dtype=self.embedding.weight.dtype)
        _embedding_tanh_kernel[(num_rows,)](
            self.embedding.weight, x_flat, out,
            emb_dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(*x_shape[:-1], emb_dim) if len(x_shape) > 1 else out
