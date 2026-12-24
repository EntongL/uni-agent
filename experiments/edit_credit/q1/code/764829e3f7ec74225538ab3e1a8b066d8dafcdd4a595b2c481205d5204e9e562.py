import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_clamp_kernel(weight_ptr, idx_ptr, out_ptr,
                        min_value,
                        embedding_dim,
                        BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    wrow_base = weight_ptr + idx.to(tl.int64) * embedding_dim
    vals = tl.load(wrow_base + dim_offsets, mask=mask)
    vals = tl.maximum(vals, min_value)
    out_base = out_ptr + row.to(tl.int64) * embedding_dim
    tl.store(out_base + dim_offsets, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, min_value, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.min_value = min_value
        self.padding_idx = padding_idx

    def forward(self, x):
        weight = self.embedding.weight
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty((batch_size, embedding_dim), device=x.device, dtype=weight.dtype)
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        _embed_clamp_kernel[(batch_size,)](
            weight, x, out,
            self.min_value,
            embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
