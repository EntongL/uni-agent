import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gather_kernel(
    emb_ptr,          # [N, E] float
    x_ptr,            # [B, S] int64 (embedding row ids)
    indices_ptr,      # [B, D] int64 (positions into S)
    out_ptr,          # [B, D, E] float
    E,
    B,
    S,
    D,
    BLOCK_E: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)

    # position selected for this (b, i)
    idx_val = tl.load(indices_ptr + pid_b * D + pid_i)
    # embedding row id at x[b, idx_val]
    row = tl.load(x_ptr + pid_b * S + idx_val)

    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < E
    vals = tl.load(emb_ptr + row * E + offs_e, mask=mask_e)
    tl.store(out_ptr + (pid_b * D + pid_i) * E + offs_e, vals, mask=mask_e)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x, indices):
        B, S = x.shape
        D = indices.shape[1]
        E = self.embedding_dim
        N = self.num_embeddings

        emb = self.embedding.weight  # [N, E]
        out = torch.empty((B, D, E), device=emb.device, dtype=emb.dtype)

        BLOCK_E = triton.next_power_of_2(E)
        # keep grid modest: one program per (b, i)
        grid = (B, D)
        _embed_gather_kernel[grid](
            emb, x, indices, out,
            E, B, S, D,
            BLOCK_E=BLOCK_E,
        )
        return out
