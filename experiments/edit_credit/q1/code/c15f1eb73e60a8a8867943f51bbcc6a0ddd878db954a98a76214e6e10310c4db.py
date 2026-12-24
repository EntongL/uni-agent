import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_gather_kernel(
    table_ptr,      # * (num_embeddings, E)
    x_ptr,          # * (B, S)  token ids (int64)
    idx_ptr,        # * (B, K)  gather indices into S (int64)
    out_ptr,        # * (B, K, E)
    S, K, E,
    BLOCK_E: tl.constexpr,
):
    pid_bk = tl.program_id(0)
    # number of K programs per batch is K; total B*K
    pid_b = pid_bk // K
    pid_k = pid_bk % K

    # token id: x[b, idx[b,k]]
    idx_val = tl.load(idx_ptr + pid_b * K + pid_k)
    token_id = tl.load(x_ptr + pid_b * S + idx_val)

    e_off = tl.arange(0, BLOCK_E)
    mask = e_off < E
    # table row: table[token_id, e]
    val = tl.load(table_ptr + token_id * E + e_off, mask=mask)
    out_base = (pid_b * K + pid_k) * E + e_off
    tl.store(out_ptr + out_base, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x, indices):
        table = self.embedding.weight
        B, S = x.shape
        K = indices.shape[1]
        E = self.embedding_dim

        out = torch.empty((B, K, E), device=x.device, dtype=table.dtype)

        BLOCK_E = triton.next_power_of_2(E)
        if BLOCK_E > 1024:
            BLOCK_E = 1024

        grid = (B * K,)
        _embed_gather_kernel[grid](
            table, x, indices, out,
            S, K, E,
            BLOCK_E=BLOCK_E,
        )
        return out
