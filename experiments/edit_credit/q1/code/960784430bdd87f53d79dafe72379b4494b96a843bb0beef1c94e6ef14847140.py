import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(table, idx, out, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    ids = tl.load(idx + pid)
    vals = tl.load(table + ids * BLOCK_D + offs_d)
    tl.store(out + pid * BLOCK_D + offs_d, vals)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        n = x.shape[0]
        dim = self.embedding_dim
        if self.inputs == "stack":
            out = torch.empty((1, n, dim), device=x.device, dtype=self.embedding.weight.dtype)
        else:
            out = torch.empty((n, dim), device=x.device, dtype=self.embedding.weight.dtype)
        grid = (n,)
        _embedding_kernel[grid](
            self.embedding.weight, x, out,
            BLOCK_D=dim,
        )
        return out
