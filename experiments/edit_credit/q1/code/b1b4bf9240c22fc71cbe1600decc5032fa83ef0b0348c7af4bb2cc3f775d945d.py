import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_round_kernel(
    weight_ptr,
    idx_ptr,
    out_ptr,
    vocab_size,
    emb_dim,
    n_rows,
    TILE_EMB: tl.constexpr,
):
    row0 = tl.program_id(0) * 8
    row_mask = (row0 + tl.arange(0, 8)) < n_rows
    rows = tl.where(row_mask, row0 + tl.arange(0, 8), 0)
    for eb in tl.range(0, emb_dim, TILE_EMB):
        cols = eb + tl.arange(0, TILE_EMB)
        wbase = weight_ptr + rows[:, None] * emb_dim
        wrow = tl.load(wbase + cols[None, :], mask=row_mask[:, None], other=0.0)
        wrow = tl.where((wrow >= 0.0), wrow + 0.5, wrow - 0.5).to(tl.int64).to(wrow.dtype)
        wrow = tl.where(wrow < 0.0, wrow - 1.0, wrow)
        obase = out_ptr + rows[:, None] * emb_dim
        tl.store(obase + cols[None, :], wrow, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        dev = x.device
        x = x.reshape(-1)
        n_rows = x.numel()
        emb_dim = weight.shape[1]
        vocab_size = weight.shape[0]
        if n_rows == 0:
            return torch.empty((0, emb_dim), device=dev, dtype=weight.dtype)
        idx = x.to(dev, non_blocking=True).contiguous()
        if idx.dtype != torch.long:
            idx = idx.long()
        out = torch.empty((n_rows, emb_dim), device=dev, dtype=weight.dtype)
        _embed_round_kernel[(triton.cdiv(n_rows, 8),)](
            weight, idx, out, vocab_size, emb_dim, n_rows,
            TILE_EMB=32,
        )
        return out
