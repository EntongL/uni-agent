import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    emb_ptr,          # *float32  [num_embeddings, embedding_dim]
    idx_ptr,          # *int64    [N]
    out_ptr,          # *float32  [N, embedding_dim]
    n_tokens,
    embedding_dim,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    dmask = d < embedding_dim
    idx = tl.load(idx_ptr + row)
    base = idx.to(tl.int64) * embedding_dim
    vals = tl.load(emb_ptr + base + d, mask=dmask, other=0.0)
    vals = tl.abs(vals)
    tl.store(out_ptr + row * embedding_dim + d, vals, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        emb = self.embedding.weight
        x = x.reshape(-1)
        n_tokens = x.shape[0]
        embedding_dim = emb.shape[1]
        out = torch.empty((n_tokens, embedding_dim), dtype=emb.dtype, device=emb.device)
        BLOCK_D = triton.next_power_of_2(embedding_dim)
        _embedding_abs_kernel[(n_tokens,)](
            emb, x, out, n_tokens, embedding_dim, BLOCK_D=BLOCK_D
        )
        return out
