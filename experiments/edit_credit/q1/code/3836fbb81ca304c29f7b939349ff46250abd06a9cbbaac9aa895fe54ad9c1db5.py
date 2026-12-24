import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(weight, indices, out, embedding_dim,
                             num_indices, BLOCK_DIM: tl.constexpr):
    idx = tl.program_id(0)
    if idx >= num_indices:
        return
    row = tl.load(indices + idx)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    vals = tl.load(weight + row * embedding_dim + cols, mask=mask, other=0.0)
    tl.store(out + idx * embedding_dim + cols, vals, mask=mask)


@triton.jit
def _embedding_cat_kernel(weight, indices, out, embedding_dim,
                           BLOCK_DIM: tl.constexpr):
    idx = tl.program_id(0)
    row = tl.load(indices + idx)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    vals = tl.load(weight + row * embedding_dim + cols, mask=mask, other=0.0)
    tl.store(out + idx * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        weight = self.embedding.weight
        indices = torch.cat(x) if isinstance(x, (list, tuple)) else x
        num_indices = indices.numel()
        embedding_dim = weight.shape[1]
        out = torch.empty((num_indices, embedding_dim),
                          dtype=weight.dtype, device=weight.device)
        block_dim = triton.next_power_of_2(embedding_dim)
        grid = (num_indices,)
        _embedding_stack_kernel[grid](
            weight, indices, out, embedding_dim, num_indices,
            BLOCK_DIM=block_dim,
        )
        return out
