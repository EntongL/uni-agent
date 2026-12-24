import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(table, idx, out, num_seq, dim, BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // dim
    d = pid % dim
    if i < num_seq:
        row = tl.load(idx + i)
        val = tl.load(table + row * dim + d)
        tl.store(out + i * dim + d, val)


@triton.jit
def _embedding_cat_kernel(table, idx, out, dim, BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // dim
    d = pid % dim
    row = tl.load(idx + i)
    val = tl.load(table + row * dim + d)
    tl.store(out + i * dim + d, val)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        table = self.embedding.weight
        idx = x
        dim = self.embedding.embedding_dim
        num_seq = idx.shape[0]
        if self.inputs == "stack":
            out = torch.empty((num_seq, dim), device=idx.device, dtype=table.dtype)
            grid = (num_seq * dim,)
            _embedding_stack_kernel[grid](table, idx, out, num_seq, dim, BLOCK_DIM=1)
        else:
            out = torch.empty((num_seq, dim), device=idx.device, dtype=table.dtype)
            grid = (num_seq * dim,)
            _embedding_cat_kernel[grid](table, idx, out, dim, BLOCK_DIM=1)
        return out
