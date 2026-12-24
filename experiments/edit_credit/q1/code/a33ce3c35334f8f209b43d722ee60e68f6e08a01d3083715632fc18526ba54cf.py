import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(weight, indices, out,
                       EMBEDDING_DIM: tl.constexpr):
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
        out = torch.empty((num_idx, self.embedding_dim),
                          dtype=weight.dtype, device=weight.device)
        _embedding_kernel[(num_idx,)](
            weight, x, out,
            EMBEDDING_DIM=self.embedding_dim,
        )
        return out
