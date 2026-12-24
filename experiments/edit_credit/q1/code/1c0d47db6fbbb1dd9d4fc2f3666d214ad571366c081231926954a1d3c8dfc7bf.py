import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(table, idx, out, dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    mask = d < dim
    row = tl.load(idx + pid)
    val = tl.load(table + row * dim + d, mask=mask, other=0.0)
    tl.store(out + pid * dim + d, val, mask=mask)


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
        out = torch.empty((num_seq, dim), device=idx.device, dtype=table.dtype)
        grid = (num_seq,)
        _embedding_kernel[grid](table, idx, out, dim, BLOCK=32)
        return out
