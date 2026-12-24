import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(emb_ptr, add_ptr, idx_ptr, out_ptr,
                          idx_dim, E, N,
                          BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    d0 = tl.program_id(1)

    idx = tl.load(idx_ptr + row * idx_dim + d0)

    base = (idx * E) + d0
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < E

    e = tl.load(emb_ptr + offs, mask=mask)
    a = tl.load(add_ptr + tl.arange(0, BLOCK_SIZE), mask=mask)
    res = e + a
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.add_value_shape = add_value_shape
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        B, S = indices.shape
        E = self.embedding_dim
        N = self.num_embeddings
        idx_dim = S

        out = torch.empty((B, S, E), device=indices.device, dtype=self.embedding.weight.dtype)
        emb = self.embedding.weight
        addv = self.add_value

        BLOCK_SIZE = triton.next_power_of_2(E)
        grid = (B * S, E)
        _embedding_add_kernel[grid](emb, addv, indices, out,
                                    idx_dim, E, N,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out
