import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(emb_weight, indices, out,
                           embedding_dim,
                           BLOCK_DIM: tl.constexpr):
    pid_row = tl.program_id(0)
    idx = tl.load(indices + pid_row)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    # Gather the embedding row for this index
    vals = tl.load(emb_weight + idx * embedding_dim + dim_offsets, mask=mask)
    # Apply tanh
    vals = tl.math.tanh(vals)
    # Store result
    tl.store(out + pid_row * embedding_dim + dim_offsets, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        emb_weight = self.embedding.weight
        batch_size = x.shape[0]
        embedding_dim = emb_weight.shape[1]
        out = torch.empty((batch_size, embedding_dim), device=x.device, dtype=emb_weight.dtype)
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        _embedding_tanh_kernel[(batch_size,)](
            emb_weight, x, out,
            embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
