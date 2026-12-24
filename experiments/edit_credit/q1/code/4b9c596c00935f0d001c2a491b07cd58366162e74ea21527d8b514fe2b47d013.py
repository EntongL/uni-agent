import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(weight, indices, out, embedding_dim,
                       is_stack: tl.constexpr, num_indices,
                       BLOCK_DIM: tl.constexpr):
    idx = tl.program_id(0)
    row = tl.load(indices + idx)
    dim = tl.arange(0, BLOCK_DIM)
    mask = dim < embedding_dim
    vals = tl.load(weight + row * embedding_dim + dim, mask=mask, other=0.0)
    if is_stack:
        tl.store(out + idx * embedding_dim + dim, vals, mask=mask)
    else:
        tl.store(out + idx * embedding_dim + dim, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        weight = self.embedding.weight
        indices = x
        num_indices = indices.shape[0]
        embedding_dim = weight.shape[1]
        is_stack = (self.inputs == "stack")
        out = torch.empty((num_indices, embedding_dim),
                          dtype=weight.dtype, device=weight.device)
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        _embedding_kernel[(num_indices,)](
            weight, indices, out, embedding_dim,
            is_stack, num_indices,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
