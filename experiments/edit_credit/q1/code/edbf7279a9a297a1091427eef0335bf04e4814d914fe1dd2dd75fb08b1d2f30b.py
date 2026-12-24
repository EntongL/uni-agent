import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gather_kernel(embed_ptr, x_ids_ptr, idx_ptr, out_ptr,
                       B, S, K, D,
                       BLOCK_D: tl.constexpr):
    pid_bk = tl.program_id(0)
    # map pid_bk -> (b, k)
    b = pid_bk // K
    k = pid_bk % K

    # token id: x[b, indices[b, k]]
    ind = tl.load(idx_ptr + b * K + k)          # scalar, in [0, S)
    tok = tl.load(x_ids_ptr + b * S + ind)      # scalar token id

    d_off = tl.arange(0, BLOCK_D)
    mask = d_off < D
    # embedding[tok, d]
    val = tl.load(embed_ptr + tok * D + d_off, mask=mask)
    tl.store(out_ptr + (b * K + k) * D + d_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.index_dim = index_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x, indices):
        B, S = x.shape
        K = indices.shape[1]
        D = self.embedding_dim

        embed = self.embedding.weight  # (num_embeddings, D)
        out = torch.empty((B, K, D), device=x.device, dtype=embed.dtype)

        BLOCK_D = triton.next_power_of_2(D)
        grid = (B * K,)
        _emb_gather_kernel[grid](
            embed, x, indices, out,
            B, S, K, D,
            BLOCK_D=BLOCK_D,
        )
        return out
