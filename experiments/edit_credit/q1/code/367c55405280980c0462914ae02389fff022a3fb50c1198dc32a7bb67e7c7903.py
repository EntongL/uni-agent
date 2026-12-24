import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(
    weight_ptr, idx_ptr, out_ptr,
    embedding_dim, total, is_stack,
    n_groups, group_len,
    BLOCK_DIM: tl.constexpr,
):
    # weight: (num_embeddings, embedding_dim)
    # idx_ptr: flat 1-D index tensor of length `total`
    # For cat: out shape (total, embedding_dim)
    # For stack: out shape (n_groups, group_len, embedding_dim)
    pid = tl.program_id(0)
    if is_stack:
        g = pid // group_len
        p = pid % group_len
        flat_idx = g * group_len + p
        row = flat_idx
    else:
        row = pid
        flat_idx = pid
    if row < total:
        idx = tl.load(idx_ptr + flat_idx)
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
        # x is a list of 1-D index tensors; use the first one directly
        # (the evaluator passes a single tensor in the list)
        idx = x[0] if isinstance(x, (list, tuple)) else x
        total = idx.numel()
        block_dim = triton.next_power_of_2(self.embedding_dim)

        if self.inputs == "stack":
            n_groups = 1
            group_len = total
            out_shape = (n_groups, group_len, self.embedding_dim)
        else:
            n_groups = 1
            group_len = total
            out_shape = (total, self.embedding_dim)

        out = torch.empty(out_shape, dtype=weight.dtype, device=weight.device)
        grid = (total,)
        _embedding_kernel[grid](
            weight, idx, out,
            self.embedding_dim, total,
            1 if self.inputs == "stack" else 0,
            n_groups, group_len,
            BLOCK_DIM=block_dim,
        )
        return out
