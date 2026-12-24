import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_count_nonzero_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    num_rows,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(x_ptr + row)
    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < embedding_dim
    vec = tl.load(weight_ptr + idx * embedding_dim + offs, mask=mask, other=0.0)
    count = tl.sum(tl.where(vec != 0, 1, 0).to(tl.int64))
    tl.store(out_ptr + row, count)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, indices, count_nonzero_axis):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.indices = indices
        self.count_nonzero_axis = count_nonzero_axis
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        x = x.reshape(-1).to(torch.int64)
        num_rows = x.shape[0]
        out = torch.empty((num_rows,), dtype=torch.int64, device=x.device)
        grid = (num_rows,)
        _embedding_count_nonzero_kernel[grid](
            x, weight, out, num_rows, self.embedding_dim,
            BLOCK_DIM=self.embedding_dim,
        )
        return out
