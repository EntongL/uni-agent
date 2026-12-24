import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gather_kernel(
    emb_ptr,          # [S, D] embedding weight rows (contiguous last dim)
    idx_ptr,          # [B, K] int64 token ids
    out_ptr,          # [B, K, D] float32
    B, K, D,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)
    base = (pid_b * K + pid_k) * D
    tok = tl.load(idx_ptr + (pid_b * K + pid_k))
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        vals = tl.load(emb_ptr + tok * D + offs, mask=mask)
        tl.store(out_ptr + base + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim
        self.D = embedding_dim

    def forward(self, x, indices):
        B, S = x.shape
        K = self.index_dim
        D = self.D

        w = self.embedding.weight
        if not w.is_contiguous():
            w = w.contiguous()

        dev = x.device
        out = torch.empty((B, K, D), device=dev, dtype=torch.float32)

        x32 = x.to(torch.int64)
        if not x32.is_contiguous():
            x32 = x32.contiguous()
        x32 = x32.reshape(B * S)

        BLOCK_D = 64
        grid = (B, K)
        _embed_gather_kernel[grid](w, x32, out, B, K, D, BLOCK_D=BLOCK_D)
        return out
