import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gather_kernel(
    W,          # weight table (E, D) fp32, row-major
    tok,        # token ids (B, S) int64
    idx,        # index ids (B, K) int64
    out,        # output (B, K, D) fp32, row-major
    E, S, D, K,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)

    # seq position chosen by indices[b, k]
    seq_pos = tl.load(idx + pid_b * K + pid_k)          # scalar int
    tok_id = tl.load(tok + pid_b * S + seq_pos)          # scalar int (vocab id)

    d_off = tl.arange(0, BLOCK_D)
    d_mask = d_off < D

    base = W + tok_id * D
    vals = tl.load(base + d_off, mask=d_mask, other=0.0)

    out_ptr = out + ((pid_b * K + pid_k) * D) + d_off
    tl.store(out_ptr, vals, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self._BLOCK_D = 256  # power of two >= embedding_dim (256)

    def forward(self, x, indices):
        B, S = x.shape
        K = indices.shape[1]
        D = self.embedding_dim

        W = self.embedding.weight
        if W.dtype != torch.float32:
            W = W.float()

        out = torch.empty((B, K, D), device=x.device, dtype=torch.float32)

        BLOCK_D = self._BLOCK_D
        grid = (B, K)
        _emb_gather_kernel[grid](
            W, x, indices, out,
            self.num_embeddings, S, D, K,
            BLOCK_D=BLOCK_D,
        )
        return out
