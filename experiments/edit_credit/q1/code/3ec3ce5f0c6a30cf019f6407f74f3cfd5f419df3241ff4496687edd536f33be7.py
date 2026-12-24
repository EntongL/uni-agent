import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(
    weight_ptr, x0_ptr, x1_ptr, x2_ptr, x3_ptr, x4_ptr,
    out_ptr, embedding_dim,
    BLOCK_D: tl.constexpr,
):
    # x is a list of 5 scalar index tensors (each numel == 1)
    # stack: out shape [5, 1, embedding_dim]
    row = tl.program_id(0)
    if row == 0:
        idx = tl.load(x0_ptr)
    elif row == 1:
        idx = tl.load(x1_ptr)
    elif row == 2:
        idx = tl.load(x2_ptr)
    elif row == 3:
        idx = tl.load(x3_ptr)
    else:
        idx = tl.load(x4_ptr)
    dim_off = tl.arange(0, BLOCK_D)
    dim_mask = dim_off < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + dim_off,
                   mask=dim_mask, other=0.0)
    tl.store(out_ptr + row * embedding_dim + dim_off, vals, mask=dim_mask)


@triton.jit
def _embedding_cat_kernel(
    weight_ptr, x0_ptr, x1_ptr, x2_ptr, x3_ptr, x4_ptr,
    out_ptr, embedding_dim,
    BLOCK_D: tl.constexpr,
):
    # x is a list of 5 scalar index tensors (each numel == 1)
    # cat: out shape [5, embedding_dim]
    row = tl.program_id(0)
    if row == 0:
        idx = tl.load(x0_ptr)
    elif row == 1:
        idx = tl.load(x1_ptr)
    elif row == 2:
        idx = tl.load(x2_ptr)
    elif row == 3:
        idx = tl.load(x3_ptr)
    else:
        idx = tl.load(x4_ptr)
    dim_off = tl.arange(0, BLOCK_D)
    dim_mask = dim_off < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + dim_off,
                   mask=dim_mask, other=0.0)
    tl.store(out_ptr + row * embedding_dim + dim_off, vals, mask=dim_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        embedding_dim = self.embedding.embedding_dim
        BLOCK_D = max(16, triton.next_power_of_2(embedding_dim))
        num_rows = len(x)
        if self.inputs == "stack":
            out = torch.empty((num_rows, 1, embedding_dim),
                              device=x[0].device, dtype=self.embedding.weight.dtype)
            _embedding_stack_kernel[(num_rows,)](
                self.embedding.weight, x[0], x[1], x[2], x[3], x[4],
                out, embedding_dim,
                BLOCK_D=BLOCK_D,
            )
            return out
        else:
            out = torch.empty((num_rows, embedding_dim),
                              device=x[0].device, dtype=self.embedding.weight.dtype)
            _embedding_cat_kernel[(num_rows,)](
                self.embedding.weight, x[0], x[1], x[2], x[3], x[4],
                out, embedding_dim,
                BLOCK_D=BLOCK_D,
            )
            return out
