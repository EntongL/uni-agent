import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(indices, weight, out,
                      embedding_dim,
                      BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(indices + row)
    d = tl.arange(0, BLOCK_D)
    mask = d < embedding_dim
    vals = tl.load(weight + idx * embedding_dim + d, mask=mask)
    tl.store(out + row * embedding_dim + d, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.embedding_dim),
                          device=x.device, dtype=self.weight.dtype)
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        _embedding_kernel[(x.shape[0],)](x, self.weight, out,
                                         self.embedding_dim,
                                         BLOCK_D=BLOCK_D)
        return out
