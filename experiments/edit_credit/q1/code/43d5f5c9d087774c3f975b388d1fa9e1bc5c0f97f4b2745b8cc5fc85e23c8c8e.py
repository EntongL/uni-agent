import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_tanh_1d_kernel(w_ptr, idx_ptr, out_ptr,
                          seq_len, emb_dim,
                          BLOCK_SIZE: tl.constexpr):
    # Each program handles BLOCK_SIZE consecutive output elements
    # Output is laid out as (seq_len, emb_dim) in row-major order
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    elem_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # For each element, compute which row and col it belongs to
    rows = elem_offsets // emb_dim
    cols = elem_offsets % emb_dim
    # Load the vocabulary index for each row
    vocab_indices = tl.load(idx_ptr + rows)
    # Compute flat offset into weight matrix (vocab_size x emb_dim)
    flat_w_offsets = vocab_indices.to(tl.int64) * emb_dim + cols
    # Load weights
    vals = tl.load(w_ptr + flat_w_offsets)
    # Apply tanh
    result = tl.math.tanh(vals)
    # Store
    tl.store(out_ptr + elem_offsets, result)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1).contiguous()
        seq_len = x_flat.shape[0]
        emb_dim = self.embedding_dim
        total_elements = seq_len * emb_dim

        out = torch.empty((seq_len, emb_dim), device=x.device, dtype=self.embedding.weight.dtype)
        out_flat = out.reshape(-1)

        BLOCK_SIZE = triton.next_power_of_2(emb_dim)
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _embed_tanh_1d_kernel[grid](
            self.embedding.weight, x_flat, out_flat,
            seq_len, emb_dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(*x_shape[:-1], emb_dim) if len(x_shape) > 1 else out
