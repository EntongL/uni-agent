import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gt_kernel(
    weight_ptr,        # [num_embeddings, embedding_dim] float
    indices_ptr,       # [batch_size, seq_len] int64
    out_ptr,           # [batch_size, seq_len, embedding_dim] bool
    num_embeddings,
    embedding_dim,
    rows,              # batch_size * seq_len (number of token rows)
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.program_id(1)

    idx = tl.load(indices_ptr + r)
    idx_ok = (idx >= 0) & (idx < num_embeddings)

    d = c * BLOCK + tl.arange(0, BLOCK)
    mask = (d < embedding_dim) & idx_ok

    val = tl.load(weight_ptr + idx * embedding_dim + d, mask=mask, other=0.0)
    res = val > 0.5
    tl.store(out_ptr + r * embedding_dim + d, res, mask=(d < embedding_dim))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, seq_len = x.shape
        embedding_dim = self.embedding_dim
        device = x.device

        out = torch.empty((batch_size, seq_len, embedding_dim), dtype=torch.bool, device=device)

        weight = self.embedding.weight
        BLOCK = 512  # >= embedding_dim (300); single tile along dim

        rows = batch_size * seq_len
        # keep the largest grid axis <= 65535 (NPU coreDim limit)
        if rows > 65535:
            r = 65535
            c = (rows + r - 1) // r
        else:
            r = rows
            c = 1
        grid = (r, c)
        _emb_gt_kernel[grid](
            weight,
            x,
            out,
            self.num_embeddings,
            embedding_dim,
            rows,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
