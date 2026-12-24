import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(
    weight_ptr,          # *f32  [num_embeddings, embedding_dim]
    idx_ptr,             # *i64  [batch_size, seq_len]
    out_ptr,             # *i1   [batch_size, seq_len, embedding_dim]
    seq_len,
    embedding_dim,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)          # token index in [0, batch*seq)
    d = tl.program_id(1)            # column tile

    tok = row % seq_len
    b = (row - tok) // seq_len
    idx = tl.load(idx_ptr + b * seq_len + tok)

    d_off = d * TILE + tl.arange(0, TILE)
    d_mask = d_off < embedding_dim

    val = tl.load(weight_ptr + idx * embedding_dim + d_off, mask=d_mask)
    res = (val > 0.5).to(tl.int1)
    tl.store(out_ptr + row * embedding_dim + d_off, res, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        idx = x.reshape(-1).to(torch.int64)
        n_tok = idx.numel()
        emb_dim = self.embedding_dim
        out = torch.empty((n_tok, emb_dim), dtype=torch.bool, device=x.device)

        TILE = 128
        num_tiles = triton.cdiv(emb_dim, TILE)
        _embed_gt_kernel[(n_tok, num_tiles)](
            weight,
            idx,
            out,
            x.shape[-1] if x.dim() >= 2 else 1,
            emb_dim,
            TILE=TILE,
        )

        if x.dim() >= 2:
            out = out.view(x.shape[0], x.shape[1], emb_dim)
        return out
