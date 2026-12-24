import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(embedding, indices, out,
                             embedding_dim: tl.constexpr,
                             num_idx, is_stack):
    pid = tl.program_id(0)
    # For stack: out shape [num_idx, embedding_dim]; row = pid
    # For cat: out shape [num_idx, embedding_dim]; row = pid
    row = pid
    if row < num_idx:
        idx = tl.load(indices + row)
        cols = tl.arange(0, embedding_dim)
        vals = tl.load(embedding + idx * embedding_dim + cols)
        tl.store(out + row * embedding_dim + cols, vals)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs
        self.embedding_dim = embedding_dim

    def forward(self, x):
        num_idx = x.shape[0]
        is_stack = 1 if self.inputs == "stack" else 0
        out = torch.empty((num_idx, self.embedding_dim),
                          dtype=self.embedding.weight.dtype,
                          device=x.device)
        grid = (num_idx,)
        _embedding_stack_kernel[grid](
            self.embedding.weight, x, out,
            embedding_dim=self.embedding_dim,
            num_idx=num_idx,
            is_stack=is_stack,
        )
        return out
