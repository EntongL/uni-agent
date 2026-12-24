import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _clamp_to_index_kernel(
    x_ptr,
    idx_ptr,
    clamp_min,
    clamp_max,
    num_embeddings,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    v = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    # C++ cast (torch.long): round half away from zero. For |v| < 0.5 this is 0,
    # +0.5 -> 0, -0.5 -> -1; clamp the result into the valid row range.
    i = tl.where(v >= 0.0, tl.floor(v + 0.5), tl.ceil(v - 0.5)).to(tl.int32)
    i = tl.minimum(tl.maximum(i, 0), num_embeddings - 1)
    tl.store(idx_ptr + offs, i)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        N = x.numel()
        E = self.embedding_dim
        idx = torch.empty((N, E), device=x.device, dtype=torch.long)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clamp_to_index_kernel[grid](
            x,
            idx,
            self.clamp_min,
            self.clamp_max,
            self.num_embeddings,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        # Gather through this module's own embedding weights (weight-consistent).
        out = F.embedding(idx.view(-1), self.embedding.weight).view(x.shape + (E,))
        return out
