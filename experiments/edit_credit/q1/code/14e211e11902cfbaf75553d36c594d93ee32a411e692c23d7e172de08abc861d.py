import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    embed_ptr,
    idx_ptr,
    out_ptr,
    n_rows,
    embedding_dim,
    BLOCK_E: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_d = tl.program_id(1)

    e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    e_mask = e_offs < n_rows
    d_mask = d_offs < embedding_dim
    mask2d = e_mask[:, None] & d_mask[None, :]

    idx = tl.load(idx_ptr + e_offs, mask=e_mask, other=0)

    src = embed_ptr + idx[:, None] * embedding_dim + d_offs[None, :]
    vals = tl.load(src, mask=mask2d, other=0.0)
    vals = tl.abs(vals)

    dst = out_ptr + e_offs[:, None] * embedding_dim + d_offs[None, :]
    tl.store(dst, vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        embed = self.embedding.weight
        idx = x.reshape(-1)
        n = idx.numel()
        out = torch.empty((n, self.embedding_dim), dtype=embed.dtype, device=embed.device)

        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        BLOCK_E = 16
        grid = (triton.cdiv(n, BLOCK_E), triton.cdiv(self.embedding_dim, BLOCK_D))

        _embedding_abs_kernel[grid](
            embed,
            idx,
            out,
            n,
            self.embedding_dim,
            BLOCK_E=BLOCK_E,
            BLOCK_D=BLOCK_D,
        )
        return out.reshape(x.shape + (self.embedding_dim,))
