import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_kernel(weight_ptr, x_ptr, idx_ptr, out_ptr,
                   S, index_dim, D,
                   BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    k = tl.program_id(1)
    # gather index for this (b, k) slot
    idx = tl.load(idx_ptr + b * index_dim + k)
    # token id at that sequence position
    row = tl.load(x_ptr + b * S + idx)
    offs_d = tl.arange(0, BLOCK_D)
    mask = offs_d < D
    vals = tl.load(weight_ptr + row * D + offs_d, mask=mask)
    tl.store(out_ptr + (b * index_dim + k) * D + offs_d, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x, indices):
        B, S = x.shape
        D = self.embedding_dim
        index_dim = self.index_dim
        weight = self.embedding.weight
        out = torch.empty((B, index_dim, D), device=x.device, dtype=weight.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        _gather_kernel[(B, index_dim)](
            weight, x, indices, out,
            S, index_dim, D,
            BLOCK_D=BLOCK_D,
        )
        return out
