import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(w_ptr, idx_ptr, add_ptr, out_ptr,
                          E,
                          BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    e = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < E
    emb = tl.load(w_ptr + e * E + offs, mask=mask)
    add = tl.load(add_ptr + offs, mask=mask)
    tl.store(out_ptr + row * E + offs, emb + add, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        w = self.embedding.weight
        add = self.add_value
        E = w.shape[1]
        B = indices.shape[0]
        S = indices.shape[1]
        out = torch.empty((B, S, E), device=indices.device, dtype=w.dtype)

        flat_idx = indices.reshape(-1).contiguous()
        BLOCK_SIZE = triton.next_power_of_2(E)
        M = B * S
        _embedding_add_kernel[(M,)](w, flat_idx, add, out, E, BLOCK_SIZE=BLOCK_SIZE)
        return out
