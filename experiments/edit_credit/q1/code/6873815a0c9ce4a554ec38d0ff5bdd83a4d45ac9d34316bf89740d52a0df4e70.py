import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_clip_kernel(
    emb_ptr,          # *T2 [num_embeddings, embedding_dim]
    idx_ptr,          # *i64 [num_tokens]
    out_ptr,          # *T2 [num_tokens, embedding_dim]
    max_norm,
    NUM_TOKENS,
    EMB_D,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK_T
    offs_t = base + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, BLOCK_D)
    # explicit row vector so 2-D masks keep both dims (avoids rank-1 collapse)
    row = tl.zeros((BLOCK_T,), dtype=tl.int32)
    tmask = row + (offs_t < NUM_TOKENS)
    dmask = row + (offs_d < EMB_D)
    load_mask = tmask[:, None] & dmask[None, :]

    idx = tl.load(idx_ptr + offs_t, mask=tmask, other=0)

    # gather the embedding row for each token index
    row_ptrs = emb_ptr + (idx.to(tl.int32) * EMB_D) + offs_d[None, :]
    gathered = tl.load(row_ptrs, mask=load_mask, other=0.0)

    # torch.clip(x, max=max_norm) == min(x, max_norm)
    clipped = tl.minimum(gathered, max_norm)

    out_ptrs = out_ptr + (offs_t * EMB_D)[:, None] + offs_d[None, :]
    tl.store(out_ptrs, clipped, mask=load_mask)


def _next_pow2(n: int) -> int:
    n = max(1, int(n))
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.max_norm = float(max_norm)
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)

    def forward(self, x):
        x_flat = x.reshape(-1)
        dev = x.device
        emb = self.embedding.weight
        dtype = emb.dtype
        N = int(x_flat.shape[0])
        D = self.embedding_dim

        out = torch.empty((N, D), device=dev, dtype=dtype)
        if N == 0:
            return out.reshape(list(x.shape) + [D])

        BLOCK_T = min(_next_pow2(N), 1024)
        BLOCK_D = min(_next_pow2(D), 1024)
        grid = (triton.cdiv(N, BLOCK_T),)

        _embed_clip_kernel[grid](
            emb, x_flat, out, self.max_norm, N, D,
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
        )
        return out.reshape(list(x.shape) + [D])


if __name__ == "__main__":
    pass
