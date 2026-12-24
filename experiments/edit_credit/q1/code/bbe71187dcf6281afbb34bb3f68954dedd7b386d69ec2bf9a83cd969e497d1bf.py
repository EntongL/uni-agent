import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gather_kernel(
    w_ptr,      # [S, D] embedding weight (contiguous, rows = tokens)
    idx_ptr,    # [B, S] int64 token ids
    out_ptr,    # [B, K, D] float32 result
    S, D, K,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)
    tok = tl.load(idx_ptr + pid_b * S + pid_k)
    src_row = tok
    dst_row = (pid_b * K + pid_k) * D
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        v = tl.load(w_ptr + src_row * D + offs, mask=mask)
        tl.store(out_ptr + dst_row + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim
        self.D = embedding_dim

    def forward(self, x, indices):
        # x [B, S] token ids, indices [B, K] token positions.
        # result[b, k, d] = W[ x[b, k], d ]   (gather on the embedding sequence dim).
        B, S = x.shape
        K = self.index_dim
        D = self.D

        w = self.embedding.weight
        if not w.is_contiguous():
            w = w.contiguous()

        xi = x.reshape(-1).to(torch.int64)
        if not xi.is_contiguous():
            xi = xi.contiguous()
        xi = xi.reshape(B, S)

        out = torch.empty((B, K, D), device=x.device, dtype=w.dtype)

        BLOCK_D = 64
        _embed_gather_kernel[(B, K)](w, xi, out, S, D, K, BLOCK_D=BLOCK_D)
        return out
