import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(table, idx, out, n, dim, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n
    ids = tl.load(idx + offs_n, mask=mask_n, other=0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim
    vals = tl.load(table + ids[:, None] * dim + offs_d[None, :],
                   mask=mask_n[:, None] & mask_d[None, :], other=0)
    tl.store(out + offs_n[:, None] * dim + offs_d[None, :], vals,
             mask=mask_n[:, None] & mask_d[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = torch.as_tensor(x)
        n = x.shape[0]
        dim = self.embedding_dim
        out = torch.empty((n, dim), device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_D = 1
        while BLOCK_D < dim:
            BLOCK_D *= 2
        grid = (n,)
        _embedding_kernel[grid](
            self.embedding.weight, x, out, n, dim,
            BLOCK_N=1, BLOCK_D=BLOCK_D,
        )
        if self.inputs == "stack":
            return out.unsqueeze(0)
        return out
