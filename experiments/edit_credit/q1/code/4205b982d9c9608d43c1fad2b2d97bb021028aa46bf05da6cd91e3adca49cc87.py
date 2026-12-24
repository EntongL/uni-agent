import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_relu_kernel(
    weight_ptr,
    idx_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    base = weight_ptr + idx * embedding_dim
    vals = tl.load(base + offs, mask=mask)
    vals = tl.maximum(vals, 0.0)
    tl.store(out_ptr + row * embedding_dim + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_num, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(embedding_num, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.embedding_dim),
                          dtype=weight.dtype, device=weight.device)
        BLOCK_SIZE = triton.next_power_of_2(self.embedding_dim)
        _embedding_relu_kernel[(x.shape[0],)](
            weight, x, out, self.embedding_dim, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
