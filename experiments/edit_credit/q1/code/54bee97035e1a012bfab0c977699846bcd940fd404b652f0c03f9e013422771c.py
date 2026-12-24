import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_to_idx_kernel(x_ptr, idx_ptr, num_cols, clamp_min, clamp_max, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_offs = tl.arange(0, BLOCK)
    mask = col_offs < num_cols
    x = tl.load(x_ptr + row * num_cols + col_offs, mask=mask, other=0.0)
    y = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    tl.store(idx_ptr + row * num_cols + col_offs, y.to(tl.int64), mask=mask)


@triton.jit
def _embedding_kernel(idx_ptr, table_ptr, out_ptr, num_cols, embedding_dim,
                       BLOCK_DIM: tl.constexpr):
    flat = tl.program_id(0)
    dim_offs = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offs < embedding_dim
    idx = tl.load(idx_ptr + flat)
    row_base = table_ptr + idx * embedding_dim
    vals = tl.load(row_base + dim_offs, mask=dim_mask, other=0.0)
    tl.store(out_ptr + flat * embedding_dim + dim_offs, vals, mask=dim_mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        n_elements = num_rows * num_cols
        idx = torch.empty((num_rows, num_cols), dtype=torch.int64, device=x.device)
        _clamp_to_idx_kernel[(num_rows,)](
            x, idx, num_cols, self.clamp_min, self.clamp_max,
            BLOCK=128,
        )
        out = torch.empty((num_rows, num_cols, self.embedding_dim),
                          dtype=x.dtype, device=x.device)
        _embedding_kernel[(n_elements,)](
            idx, self.embedding.weight, out, num_cols, self.embedding_dim,
            BLOCK_DIM=64,
        )
        return out
