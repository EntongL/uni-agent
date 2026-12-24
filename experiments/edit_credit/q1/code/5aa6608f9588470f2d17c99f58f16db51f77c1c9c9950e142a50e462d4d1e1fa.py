import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(x_ptr, table_ptr, out_ptr, num_cols, embedding_dim,
                             clamp_min, clamp_max,
                             BLOCK_COL: tl.constexpr, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    col_offs = tl.arange(0, BLOCK_COL)
    col_mask = col_offs < num_cols
    x = tl.load(x_ptr + row * num_cols + col_offs, mask=col_mask, other=0.0)
    y = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    idx = y.to(tl.int64)
    dim_offs = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offs < embedding_dim
    # gather: for each col, load embedding row idx[col]
    # idx shape (BLOCK_COL,), dim shape (BLOCK_DIM,)
    rows = table_ptr + idx[:, None] * embedding_dim + dim_offs[None, :]
    mask2 = col_mask[:, None] & dim_mask[None, :]
    vals = tl.load(rows, mask=mask2, other=0.0)
    tl.store(out_ptr + (row * num_cols + col_offs)[:, None] * embedding_dim + dim_offs[None, :],
             vals, mask=mask2)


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
        out = torch.empty((num_rows, num_cols, self.embedding_dim),
                          dtype=x.dtype, device=x.device)
        _clamp_embedding_kernel[(num_rows,)](
            x, self.embedding.weight, out, num_cols, self.embedding_dim,
            self.clamp_min, self.clamp_max,
            BLOCK_COL=128, BLOCK_DIM=64,
        )
        return out
