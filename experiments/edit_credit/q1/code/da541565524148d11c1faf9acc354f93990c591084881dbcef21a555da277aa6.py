import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):
#   x          : (batch, seq_len)        int64 token ids
#   indices    : (batch, index_dim)      int64 per-row gather indices into seq_len
#   emb = self.embedding(x)              -> (batch, seq_len, embedding_dim)
#   indices_expanded = indices.unsqueeze(-1).expand(-1, -1, embedding_dim)
#   out = torch.gather(emb, 1, indices_expanded)  -> (batch, index_dim, embedding_dim)
#
# Equivalent direct form:
#   out[b, k, d] = emb_table[x[b, indices[b, k]], d]
# ---------------------------------------------------------------------------


@triton.jit
def _embed_gather_kernel(
    emb_table_ptr,     # (E, D) float32
    x_ptr,             # (B, S) int64
    idx_ptr,           # (B, K) int64
    out_ptr,           # (B, K, D) float32
    B, S, K, E, D,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)

    tok = tl.load(x_ptr + pid_b * S + tl.load(idx_ptr + pid_b * K + pid_k))

    d = tl.arange(0, BLOCK_D)
    dv = tl.load(emb_table_ptr + tok * D + d, mask=d < D, other=0.0)

    tl.store(out_ptr + (pid_b * K + pid_k) * D + d, dv, mask=d < D)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim

    def forward(self, x, indices):
        emb_table = self.embedding.weight  # (E, D) float32 contiguous
        B = x.shape[0]
        S = x.shape[1]
        K = indices.shape[1]
        E, D = emb_table.shape

        x64 = x.contiguous()
        idx64 = indices.contiguous()
        out = torch.empty((B, K, D), dtype=emb_table.dtype, device=emb_table.device)

        BLOCK_D = _next_pow2(D)
        _embed_gather_kernel[(B, K)](
            emb_table, x64, idx64, out,
            B, S, K, E, D,
            BLOCK_D=BLOCK_D,
        )
        return out


def get_inputs():
    x = torch.randint(0, 1000, (32, 64))
    indices = torch.randint(0, 64, (32, 4))
    return [x, indices]


def get_init_inputs():
    return [1000, 256, 4]
