import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_sort_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
    # Sort ascending along the embedding dim (dim is small, use a simple approach)
    # Use repeated min-extraction (selection sort) for small dims
    for i in tl.range(0, embedding_dim):
        m = tl.min(tl.where(cols >= i, vals, float('inf')))
        # find first column >= i holding the min
        is_min = (vals == m) & (cols >= i)
        # pick the smallest such column
        col = tl.min(tl.where(is_min, cols, BLOCK_DIM))
        # swap vals[col] with vals[i]
        vi = tl.sum(tl.where(cols == i, vals, 0.0))
        vc = tl.sum(tl.where(cols == col, vals, 0.0))
        vals = tl.where(cols == i, vc, vals)
        vals = tl.where(cols == col, vi, vals)
    tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.randn(num_embeddings, embedding_dim) * 0.02

    def forward(self, x):
        out = torch.empty((x.shape[0], self.embedding_dim),
                          device=x.device, dtype=self.weight.dtype)
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        _embedding_sort_kernel[(x.shape[0],)](
            self.weight, x, out, self.embedding_dim, BLOCK_DIM=BLOCK_DIM,
        )
        return out
