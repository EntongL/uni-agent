import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clip_kernel(
    emb_ptr,        # *f32 embedding weight table [N, D]
    idx_ptr,        # *i64 flattened token indices [total]
    out_ptr,        # *f32 clipped embedding result [total, D]
    embedding_dim,  # D
    max_norm,       # scalar clip max (float)
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    base = idx.to(tl.int64) * embedding_dim

    offs_d = tl.arange(0, BLOCK_DIM)
    d_mask = offs_d < embedding_dim

    vals = tl.load(emb_ptr + base + offs_d, mask=d_mask, other=0.0)
    # torch.clip(x, max=max_norm) with min=None: only upper bound applied.
    res = tl.minimum(vals, max_norm)
    tl.store(out_ptr + row * embedding_dim + offs_d, res, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.max_norm = max_norm
        self.embedding_dim = embedding_dim

    def forward(self, x):
        shape = x.shape
        x_flat = x.reshape(-1).contiguous()
        total = x_flat.shape[0]

        weight = self.embedding.weight
        emb_dim = self.embedding_dim

        out = torch.empty((total, emb_dim), dtype=weight.dtype, device=weight.device)
        if total == 0:
            return out.reshape(shape + (emb_dim,))

        weight_c = weight.contiguous()
        BLOCK_DIM = triton.next_power_of_2(emb_dim)

        grid = (total,)
        _embedding_clip_kernel[grid](
            weight_c, x_flat, out,
            emb_dim, float(self.max_norm),
            BLOCK_DIM=BLOCK_DIM,
        )
        return out.reshape(shape + (emb_dim,))
