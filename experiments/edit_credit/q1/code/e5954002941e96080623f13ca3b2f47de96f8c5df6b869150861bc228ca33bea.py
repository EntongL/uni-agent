import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    embed_ptr,
    out_ptr,
    ids_ptr,
    embedding_dim,
    num_rows,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs_c = col * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs_c < embedding_dim
    idx = tl.load(ids_ptr + row)
    offs = idx * embedding_dim + offs_c
    vals = tl.load(embed_ptr + offs, mask=mask)
    vals = tl.abs(vals)
    out_off = row * embedding_dim + offs_c
    tl.store(out_ptr + out_off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.contiguous()
        embed = self.embedding.weight
        num_rows = x.shape[0]
        out = torch.empty((num_rows, self.embedding_dim),
                          dtype=embed.dtype, device=embed.device)
        BLOCK_E = 16
        grid = (num_rows, triton.cdiv(self.embedding_dim, BLOCK_E))
        _embedding_abs_kernel[grid](
            embed, out, x, self.embedding_dim, num_rows, BLOCK_E=BLOCK_E
        )
        return out
