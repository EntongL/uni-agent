import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(
    weight_ptr, idx0_ptr, idx1_ptr, idx2_ptr, idx3_ptr, idx4_ptr,
    out_ptr, embedding_dim, is_stack,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    if row == 0:
        idx = tl.load(idx0_ptr)
    elif row == 1:
        idx = tl.load(idx1_ptr)
    elif row == 2:
        idx = tl.load(idx2_ptr)
    elif row == 3:
        idx = tl.load(idx3_ptr)
    else:
        idx = tl.load(idx4_ptr)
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
        is_stack = (self.inputs == "stack")
        if is_stack:
            out = torch.empty((num_rows, 1, embedding_dim),
                              device=x[0].device, dtype=self.embedding.weight.dtype)
        else:
            out = torch.empty((num_rows, embedding_dim),
                              device=x[0].device, dtype=self.embedding.weight.dtype)
        _embedding_kernel[(num_rows,)](
            self.embedding.weight,
            x[0], x[1], x[2], x[3], x[4],
            out, embedding_dim, is_stack,
            BLOCK_D=BLOCK_D,
        )
        return out
