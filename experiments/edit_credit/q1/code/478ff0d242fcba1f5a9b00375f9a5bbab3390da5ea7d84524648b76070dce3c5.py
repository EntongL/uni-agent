import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(table, indices, out,
                             num_seq, embedding_dim,
                             BLOCK_SEQ: tl.constexpr, BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    seq = pid
    if seq >= num_seq:
        return
    idx = tl.load(indices + seq)
    dim = tl.arange(0, BLOCK_DIM)
    mask = dim < embedding_dim
    vals = tl.load(table + idx * embedding_dim + dim, mask=mask, other=0.0)
    tl.store(out + seq * embedding_dim + dim, vals, mask=mask)


@triton.jit
def _embedding_cat_kernel(table, indices, out,
                           num_seq, embedding_dim,
                           BLOCK_SEQ: tl.constexpr, BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    seq = pid
    if seq >= num_seq:
        return
    idx = tl.load(indices + seq)
    dim = tl.arange(0, BLOCK_DIM)
    mask = dim < embedding_dim
    vals = tl.load(table + idx * embedding_dim + dim, mask=mask, other=0.0)
    tl.store(out + seq * embedding_dim + dim, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.contiguous()
        num_seq = x.shape[0]
        device = x.device
        table = self.embedding.weight
        out = torch.empty((num_seq, self.embedding_dim),
                          dtype=table.dtype, device=device)
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        grid = (num_seq,)
        if self.inputs == "stack":
            _embedding_stack_kernel[grid](
                table, x, out, num_seq, self.embedding_dim,
                BLOCK_SEQ=1, BLOCK_DIM=BLOCK_DIM,
            )
        else:
            _embedding_cat_kernel[grid](
                table, x, out, num_seq, self.embedding_dim,
                BLOCK_SEQ=1, BLOCK_DIM=BLOCK_DIM,
            )
        return out
