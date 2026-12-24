import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    num_indices,
    embedding_dim,
    out_rows,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offsets < embedding_dim
    values = tl.load(weight_ptr + idx * embedding_dim + dim_offsets, mask=dim_mask, other=0.0)
    out_row = row if out_rows == num_indices else tl.program_id(1)
    tl.store(out_ptr + out_row * embedding_dim + dim_offsets, values, mask=dim_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        indices = x[0] if isinstance(x, (list, tuple)) else x
        num_indices = indices.shape[0]
        embedding_dim = self.embedding.embedding_dim
        weight = self.embedding.weight

        if self.inputs == "stack":
            out = torch.empty((num_indices, embedding_dim), device=weight.device, dtype=weight.dtype)
            grid = (num_indices,)
        else:
            out = torch.empty((num_indices, embedding_dim), device=weight.device, dtype=weight.dtype)
            grid = (num_indices,)

        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        _embedding_gather_kernel[grid](
            weight,
            indices,
            out,
            num_indices,
            embedding_dim,
            num_indices,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
