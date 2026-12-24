import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_ceil_clamp_kernel(
    idx_ptr,          # int64/int32 indices, shape [B]
    weight_ptr,       # embedding weight, shape [N, D]
    out_ptr,          # output, shape [B, D]
    max_val,          # scalar clamp max (may be +inf)
    D,                # embedding_dim
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    idx = tl.load(idx_ptr + row)

    # gather the embedding row for this index
    w_ptrs = weight_ptr + idx.to(tl.int64) * D + d_offs
    vals = tl.load(w_ptrs, mask=d_mask)

    # ceil
    vals = tl.ceil(vals)
    # clamp max
    vals = tl.minimum(vals, max_val)

    o_ptrs = out_ptr + row.to(tl.int64) * D + d_offs
    tl.store(o_ptrs, vals, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_val):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.max_val = max_val
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        B = x.shape[0]
        D = self.embedding_dim
        dev = x.device

        out = torch.empty((B, D), device=dev, dtype=weight.dtype)

        # choose block size as next power of 2 >= D
        BLOCK_D = triton.next_power_of_2(int(D))

        idx = x.contiguous()
        # ensure index dtype is integer for pointer arithmetic
        idx_i = idx.to(torch.int64) if idx.dtype != torch.int64 else idx

        _emb_ceil_clamp_kernel[(B,)](
            idx_i,
            weight,
            out,
            self.max_val,
            D,
            BLOCK_D=BLOCK_D,
        )
        return out
