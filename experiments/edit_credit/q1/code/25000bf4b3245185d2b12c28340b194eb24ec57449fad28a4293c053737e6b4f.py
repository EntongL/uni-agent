import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(weight, indices, out, EMBEDDING_DIM: tl.constexpr):
    idx = tl.program_id(0)
    cols = tl.arange(0, EMBEDDING_DIM)
    row = tl.load(indices + idx)
    vals = tl.load(weight + row * EMBEDDING_DIM + cols)
    tl.store(out + idx * EMBEDDING_DIM + cols, vals)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        x = x[0] if isinstance(x, (list, tuple)) else x
        seq_len = x.shape[0]
        embedding_dim = self.embedding.embedding_dim
        weight = self.embedding.weight
        if self.inputs == "stack":
            out = torch.empty((seq_len, seq_len, embedding_dim),
                              device=weight.device, dtype=weight.dtype)
        else:
            out = torch.empty((seq_len, embedding_dim),
                              device=weight.device, dtype=weight.dtype)
        _embedding_kernel[(seq_len,)](
            weight, x, out, embedding_dim,
            num_warps=1,
        )
        return out
