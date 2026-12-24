import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(weight_ptr, add_ptr, idx_ptr, out_ptr,
                    embedding_dim, seq_len, n_elem,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    e = offs // embedding_dim
    d = offs % embedding_dim
    row = e // seq_len
    col = e % seq_len
    idx = tl.load(idx_ptr + row * seq_len + col, mask=mask, other=0)
    w = tl.load(weight_ptr + idx * embedding_dim + d, mask=mask, other=0.0)
    a = tl.load(add_ptr + d, mask=mask, other=0.0)
    tl.store(out_ptr + offs, w + a, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        B = indices.shape[0]
        S = indices.shape[1]
        D = self.embedding_dim
        out = torch.empty((B, S, D), dtype=self.embedding.weight.dtype,
                          device=indices.device)
        n_elem = B * S * D
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _emb_add_kernel[grid](
            self.embedding.weight, self.add_value, indices, out,
            D, S, n_elem,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
