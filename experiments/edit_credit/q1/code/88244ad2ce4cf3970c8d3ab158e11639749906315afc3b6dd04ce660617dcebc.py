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
    axis,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(x_ptr + row)
    # gather embedding row: weight[idx, :]
    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < embedding_dim
    vec = tl.load(weight_ptr + idx * embedding_dim + offs, mask=mask, other=0.0)
    # count_nonzero along axis
    if axis == -1:
        # count along embedding_dim (last axis)
        count = tl.sum(tl.where(vec != 0, 1, 0).to(tl.int32))
        tl.store(out_ptr + row, count)
    else:
        # axis == 0: count along rows; each program handles one row,
        # accumulate into out[0] via atomic
        nz = tl.sum(tl.where(vec != 0, 1, 0).to(tl.int32))
        tl.atomic_add(out_ptr, nz)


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
        x = x.reshape(-1)
        num_rows = x.shape[0]
        axis = self.count_nonzero_axis
        if axis < 0:
            axis = axis + 2  # x has shape (num_rows, embedding_dim)

        if axis == 1:
            out = torch.empty((num_rows,), dtype=torch.int32, device=x.device)
            grid = (num_rows,)
            _embedding_count_nonzero_kernel[grid](
                x, weight, out, num_rows, self.embedding_dim, axis,
                BLOCK_DIM=self.embedding_dim,
            )
            return out
        else:
            out = torch.zeros((self.embedding_dim,), dtype=torch.int32, device=x.device)
            grid = (num_rows,)
            _embedding_count_nonzero_kernel[grid](
                x, weight, out, num_rows, self.embedding_dim, axis,
                BLOCK_DIM=self.embedding_dim,
            )
            return out
