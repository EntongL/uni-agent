import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_ceil_clamp_kernel(
    weight_ptr,
    idx_ptr,
    out_ptr,
    max_val,
    embedding_dim,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    base = weight_ptr + idx.to(tl.int64) * embedding_dim
    vals = tl.load(base + offs, mask=mask)
    vals = tl.ceil(vals)
    vals = tl.minimum(vals, max_val)
    out_base = out_ptr + row.to(tl.int64) * embedding_dim
    tl.store(out_base + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_val):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.max_val = max_val
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        out = torch.empty(x.shape + (self.embedding_dim,),
                          dtype=weight.dtype, device=weight.device)
        BLOCK_SIZE = triton.next_power_of_2(self.embedding_dim)
        _embedding_ceil_clamp_kernel[(x.numel(),)](
            weight, x, out, self.max_val, self.embedding_dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
