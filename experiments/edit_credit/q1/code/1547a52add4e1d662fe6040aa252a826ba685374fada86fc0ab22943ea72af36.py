import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(table, idx, out, n, dim, is_stack, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim
    ids = tl.load(idx + pid)
    vals = tl.load(table + ids * dim + offs_d, mask=mask_d, other=0)
    if is_stack:
        tl.store(out + 0 * n * dim + pid * dim + offs_d, vals, mask=mask_d)
    else:
        tl.store(out + pid * dim + offs_d, vals, mask=mask_d)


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
            is_stack = 1
        else:
            out = torch.empty((n, dim), device=x.device, dtype=self.embedding.weight.dtype)
            is_stack = 0
        BLOCK_D = 1
        while BLOCK_D < dim:
            BLOCK_D *= 2
        grid = (n,)
        _embedding_kernel[grid](
            self.embedding.weight, x, out, n, dim, is_stack,
            BLOCK_D=BLOCK_D,
        )
        return out
