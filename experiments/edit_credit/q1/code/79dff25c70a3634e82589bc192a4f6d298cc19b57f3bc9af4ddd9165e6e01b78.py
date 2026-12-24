import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clampmin_kernel(
    x_ptr,          # (batch,) long indices
    weight_ptr,     # (num_embeddings, embedding_dim) fp
    out_ptr,        # (batch, embedding_dim) fp
    min_value,      # scalar
    embedding_dim,  # runtime int
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(x_ptr + row)
    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < embedding_dim
    base = weight_ptr + idx.to(tl.int64) * embedding_dim
    vals = tl.load(base + offs, mask=mask)
    vals = tl.maximum(vals, min_value)
    out_off = row.to(tl.int64) * embedding_dim + offs
    tl.store(out_ptr + out_off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, min_value, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.min_value = min_value
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings

    def forward(self, x):
        weight = self.embedding.weight
        batch = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty((batch, embedding_dim), device=x.device, dtype=weight.dtype)
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        _embedding_clampmin_kernel[(batch,)](
            x, weight, out,
            self.min_value,
            embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
