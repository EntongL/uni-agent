import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(
    weight_ptr,
    idx_ptr,
    out_ptr,
    embedding_dim,
    num_idx,
    BLOCK_IDX: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.load(idx_ptr + pid)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + dim_offsets, mask=mask, other=0.0)
    tl.store(out_ptr + pid * embedding_dim + dim_offsets, vals, mask=mask)


@triton.jit
def _embedding_cat_kernel(
    weight_ptr,
    idx_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_IDX: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.load(idx_ptr + pid)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + dim_offsets, mask=mask, other=0.0)
    tl.store(out_ptr + pid * embedding_dim + dim_offsets, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        weight = self.embedding.weight
        idx = x.reshape(-1).contiguous()
        num_idx = idx.shape[0]
        embedding_dim = weight.shape[1]
        out = torch.empty((num_idx, embedding_dim), dtype=weight.dtype, device=weight.device)
        BLOCK_IDX = max(1, triton.next_power_of_2(num_idx))
        BLOCK_DIM = max(1, triton.next_power_of_2(embedding_dim))
        _embedding_stack_kernel[(num_idx,)](
            weight, idx, out, embedding_dim, num_idx,
            BLOCK_IDX=BLOCK_IDX, BLOCK_DIM=BLOCK_DIM,
        )
        if self.inputs == "stack":
            return out.unsqueeze(0)
        return out
