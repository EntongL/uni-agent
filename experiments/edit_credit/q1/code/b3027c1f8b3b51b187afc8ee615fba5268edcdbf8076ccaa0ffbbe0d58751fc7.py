import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    weight,
    idx,
    out,
    N,
    DIM,
    IS_STACK,
    BLOCK_DIM: tl.constexpr,
):
    n = tl.program_id(0)
    row = tl.load(idx + n)
    dim_off = tl.arange(0, BLOCK_DIM)
    mask = dim_off < DIM
    vals = tl.load(weight + row * DIM + dim_off, mask=mask, other=0.0)
    if IS_STACK:
        out_off = n * DIM + dim_off
    else:
        out_off = n * DIM + dim_off
    tl.store(out + out_off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        dim = self.embedding.embedding_dim
        is_stack = self.inputs == "stack"
        if is_stack:
            out = torch.empty((n, dim), device=x.device, dtype=self.embedding.weight.dtype)
        else:
            out = torch.empty((n * dim,), device=x.device, dtype=self.embedding.weight.dtype)
        block_dim = triton.next_power_of_2(dim)
        _embedding_gather_kernel[(n,)](
            self.embedding.weight,
            x,
            out,
            n,
            dim,
            is_stack,
            BLOCK_DIM=block_dim,
        )
        return out
