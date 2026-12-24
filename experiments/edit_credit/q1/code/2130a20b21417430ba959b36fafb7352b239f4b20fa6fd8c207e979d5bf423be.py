import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(X, W, OUT,
                      embedding_dim,
                      BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(X + row)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < embedding_dim
    base = idx * embedding_dim
    vals = tl.load(W + base + offs, mask=mask)
    tl.store(OUT + row * embedding_dim + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding_dict = nn.ModuleDict({"embedding": nn.Embedding(num_embeddings, embedding_dim)})
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding_dict["embedding"].weight
        n_rows = x.shape[0]
        E = self.embedding_dim
        out = torch.empty((n_rows, E), device=x.device, dtype=weight.dtype)
        BLOCK_E = triton.next_power_of_2(E)
        _embedding_kernel[(n_rows,)](x, weight, out, E, BLOCK_E=BLOCK_E)
        return out
