import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(weight, indices, out,
                             embedding_dim, num_idx,
                             EMBEDDING_DIM: tl.constexpr,
                             NUM_IDX: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.load(indices + pid)
    dim = tl.arange(0, EMBEDDING_DIM)
    vals = tl.load(weight + idx * EMBEDDING_DIM + dim)
    tl.store(out + pid * EMBEDDING_DIM + dim, vals)


@triton.jit
def _embedding_cat_kernel(weight, indices, out,
                           embedding_dim, num_idx,
                           EMBEDDING_DIM: tl.constexpr,
                           NUM_IDX: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.load(indices + pid)
    dim = tl.arange(0, EMBEDDING_DIM)
    vals = tl.load(weight + idx * EMBEDDING_DIM + dim)
    tl.store(out + pid * EMBEDDING_DIM + dim, vals)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.to(torch.int64)
        weight = self.embedding.weight
        num_idx = x.shape[0]
        if self.inputs == "stack":
            out = torch.empty((num_idx, self.embedding_dim),
                              dtype=weight.dtype, device=weight.device)
            _embedding_stack_kernel[(num_idx,)](
                weight, x, out,
                self.embedding_dim, num_idx,
                EMBEDDING_DIM=self.embedding_dim,
                NUM_IDX=num_idx,
            )
        else:
            out = torch.empty((num_idx, self.embedding_dim),
                              dtype=weight.dtype, device=weight.device)
            _embedding_cat_kernel[(num_idx,)](
                weight, x, out,
                self.embedding_dim, num_idx,
                EMBEDDING_DIM=self.embedding_dim,
                NUM_IDX=num_idx,
            )
        return out
