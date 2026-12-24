import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(weight, idx, out,
                      embedding_dim,
                      BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    idx_val = tl.load(idx + row)
    offsets = tl.arange(0, BLOCK_E)
    mask = offsets < embedding_dim
    base = weight + idx_val * embedding_dim
    vals = tl.load(base + offsets, mask=mask)
    tl.store(out + row * embedding_dim + offsets, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding_dict = nn.ModuleDict({"embedding": nn.Embedding(num_embeddings, embedding_dim)})
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding_dict["embedding"].weight
        out = torch.empty((x.shape[0], self.embedding_dim), device=x.device, dtype=weight.dtype)
        BLOCK_E = triton.next_power_of_2(self.embedding_dim)
        _embedding_kernel[(x.shape[0],)](weight, x, out, self.embedding_dim, BLOCK_E=BLOCK_E)
        return out
