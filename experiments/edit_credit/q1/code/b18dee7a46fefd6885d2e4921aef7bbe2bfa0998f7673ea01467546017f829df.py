import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    emb_ptr, idx_ptr, out_ptr,
    embedding_dim, total,
    BLOCK_DIM: tl.constexpr, BLOCK_ROW: tl.constexpr,
):
    # Each program handles a small block of input tokens.  For every token the
    # integer index is gathered, used to select the matching embedding row, and
    # the (embedding_dim,) float row is thresholded with ``> 0.5`` into a bool
    # row that mirrors ``torch.gt(embedding(x), 0.5)``.
    pid = tl.program_id(0)
    row0 = pid * BLOCK_ROW
    offs_row = row0 + tl.arange(0, BLOCK_ROW)
    row_mask = offs_row < total

    # Gather the token ids and form the byte offset into the embedding table.
    idx = tl.load(idx_ptr + offs_row, mask=row_mask, other=0)
    base = idx.to(tl.int64) * embedding_dim

    offs_d = tl.arange(0, BLOCK_DIM)
    d_mask = offs_d < embedding_dim
    mask = row_mask[:, None] & d_mask[None, :]

    # 2D gather: one embedding row per token, then threshold to bool.
    vals = tl.load(emb_ptr + base[:, None] + offs_d[None, :], mask=mask, other=0.0)
    out = vals > 0.5
    tl.store(out_ptr + offs_row[:, None] * embedding_dim + offs_d[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        # Keep the identical nn.Embedding as the reference so the weight values
        # (and their init) match; only the lookup + comparison move to Triton.
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        total = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty(total, self.embedding_dim, dtype=torch.bool, device=x.device)

        embedding_dim = self.embedding_dim
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        BLOCK_ROW = 4

        grid = (triton.cdiv(total, BLOCK_ROW),)
        _embedding_gt_kernel[grid](
            self.embedding.weight, x_flat, out,
            embedding_dim, total,
            BLOCK_DIM=BLOCK_DIM, BLOCK_ROW=BLOCK_ROW,
        )
        # Restore the reference (batch, seq_len, embedding_dim) structure.
        return out.reshape(*shape, embedding_dim)
