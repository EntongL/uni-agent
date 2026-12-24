import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(embedding_ptr, indices_ptr, add_value_ptr, out_ptr,
                          embedding_dim, B, S, BLOCK_E: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_e = tl.program_id(0)
    pid_d = tl.program_id(1)

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < embedding_dim

    add = tl.load(add_value_ptr + d_offs, mask=d_mask, other=0.0)

    e_idx = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_idx < (B * S)
    idx = tl.load(indices_ptr + e_idx, mask=e_mask, other=0)

    ptrs = embedding_ptr + idx[:, None] * embedding_dim + d_offs[None, :]
    mask2d = e_mask[:, None] & d_mask[None, :]
    vals = tl.load(ptrs, mask=mask2d, other=0.0)
    vals = vals + add[None, :]
    tl.store(out_ptr + e_idx[:, None] * embedding_dim + d_offs[None, :], vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))
        self.embedding_dim = embedding_dim

    def forward(self, x, indices):
        B, S = indices.shape
        D = self.embedding_dim
        out = torch.empty((B, S, D), device=indices.device, dtype=self.embedding.weight.dtype)
        BLOCK_E = 64
        BLOCK_D = 128
        grid = (triton.cdiv(B * S, BLOCK_E), triton.cdiv(D, BLOCK_D))
        _embedding_add_kernel[grid](
            self.embedding.weight, indices, self.add_value, out,
            D, B, S, BLOCK_E=BLOCK_E, BLOCK_D=BLOCK_D,
        )
        return out
