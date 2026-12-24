import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(
    weight_ptr, x_ptr, out_ptr,
    embedding_dim, n_groups, group_len,
    BLOCK_DIM: tl.constexpr,
):
    # x is a flat 1-D tensor of indices, laid out as n_groups groups of group_len.
    # out has shape (n_groups, group_len, embedding_dim).
    # Each program handles one (group, position) pair.
    pid = tl.program_id(0)
    g = pid // group_len
    p = pid % group_len
    idx = tl.load(x_ptr + g * group_len + p)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    values = tl.load(weight_ptr + idx * embedding_dim + dim_offsets, mask=mask, other=0)
    out_row = (g * group_len + p)
    tl.store(out_ptr + out_row * embedding_dim + dim_offsets, values, mask=mask)


@triton.jit
def _embedding_cat_kernel(
    weight_ptr, x_ptr, out_ptr,
    embedding_dim, total,
    BLOCK_DIM: tl.constexpr,
):
    # x is a flat 1-D tensor of indices of length total.
    # out has shape (total, embedding_dim).
    row = tl.program_id(0)
    if row < total:
        idx = tl.load(x_ptr + row)
        dim_offsets = tl.arange(0, BLOCK_DIM)
        mask = dim_offsets < embedding_dim
        values = tl.load(weight_ptr + idx * embedding_dim + dim_offsets, mask=mask, other=0)
        tl.store(out_ptr + row * embedding_dim + dim_offsets, values, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        indices = torch.cat(x) if isinstance(x, (list, tuple)) else x
        total = indices.numel()
        block_dim = triton.next_power_of_2(self.embedding_dim)

        if self.inputs == "stack":
            n_groups = len(x)
            group_len = x[0].numel()
            out = torch.empty((n_groups, group_len, self.embedding_dim),
                              dtype=weight.dtype, device=weight.device)
            grid = (n_groups * group_len,)
            _embedding_stack_kernel[grid](
                weight, indices, out,
                self.embedding_dim, n_groups, group_len,
                BLOCK_DIM=block_dim,
            )
            return out
        else:
            out = torch.empty((total, self.embedding_dim),
                              dtype=weight.dtype, device=weight.device)
            grid = (total,)
            _embedding_cat_kernel[grid](
                weight, indices, out,
                self.embedding_dim, total,
                BLOCK_DIM=block_dim,
            )
            return out
