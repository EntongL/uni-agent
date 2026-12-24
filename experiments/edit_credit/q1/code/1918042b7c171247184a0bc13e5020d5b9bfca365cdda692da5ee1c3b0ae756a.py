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
    for i in tl.range(0, embedding_dim):
        m = tl.min(tl.where(cols >= i, vals, float('inf')))
        is_min = (vals == m) & (cols >= i)
        col = tl.min(tl.where(is_min, cols, BLOCK_DIM))
        vi = tl.sum(tl.where(cols == i, vals, 0.0))
        vc = tl.sum(tl.where(cols == col, vals, 0.0))
        vals = tl.where(cols == i, vc, vals)
        vals = tl.where(cols == col, vi, vals)
    tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        out = torch.empty((x.shape[0], weight.shape[1]),
                          device=x.device, dtype=weight.dtype)
        embedding_dim = weight.shape[1]
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        _embedding_sort_kernel[(x.shape[0],)](
            weight, x, out, embedding_dim, BLOCK_DIM=BLOCK_DIM,
        )
        return out
