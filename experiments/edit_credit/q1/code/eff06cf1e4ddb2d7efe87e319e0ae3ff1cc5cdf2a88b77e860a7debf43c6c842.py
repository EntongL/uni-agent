import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(x_ptr, weight_ptr, out_ptr,
                            clamp_min, clamp_max,
                            total, embedding_dim,
                            GRID: tl.constexpr):
    # Clamp to [clamp_min, clamp_max] then truncate toward zero (Python int
    # semantics) to form the embedding index, then gather the row from weight.
    # A 2D gather with a per-row scalar index + masked block does not lower on
    # Ascend, so we gather one scalar element per program iteration instead.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    start = pid * GRID
    for i in range(start, total, npg):
        v = tl.load(x_ptr + i)
        c = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
        idx = tl.floor(c).to(tl.int32)
        d = i % embedding_dim
        val = tl.load(weight_ptr + idx * embedding_dim + d)
        tl.store(out_ptr + i, val)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        out = torch.empty_like(x)
        total = x.numel()
        GRID = 256
        _clamp_embedding_kernel[(GRID,)](
            x, weight, out,
            self.clamp_min, self.clamp_max,
            total, self.embedding_dim,
            GRID=GRID,
        )
        return out.view(x.shape + (self.embedding_dim,))
