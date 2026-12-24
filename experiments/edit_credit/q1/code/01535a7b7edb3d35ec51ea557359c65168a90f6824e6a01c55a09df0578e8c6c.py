import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_relu_kernel(
    indices_ptr,
    weight_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + dim_offsets, mask=mask, other=0.0)
    vals = tl.maximum(vals, 0.0)
    tl.store(out_ptr + row * embedding_dim + dim_offsets, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_num, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(embedding_num, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        out = torch.empty((x.shape[0], self.embedding_dim),
                          dtype=self.embedding.weight.dtype,
                          device=x.device)
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        _embedding_relu_kernel[(x.shape[0],)](
            x,
            self.embedding.weight,
            out,
            self.embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
