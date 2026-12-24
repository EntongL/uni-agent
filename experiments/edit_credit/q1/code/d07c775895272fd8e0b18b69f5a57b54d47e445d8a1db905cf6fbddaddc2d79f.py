import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    emb_ptr,          # *f32  embedding weight table [N, D]
    idx_ptr,          # *i?   flattened token indices [total]
    out_ptr,          # *i1   boolean result [total, D]
    embedding_dim,    # D
    total,            # number of token positions
    BLOCK_DIM: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = pid * BLOCK_ROW
    offs_row = row0 + tl.arange(0, BLOCK_ROW)
    row_mask = offs_row < total

    idx = tl.load(idx_ptr + offs_row, mask=row_mask, other=0)
    base = idx.to(tl.int64) * embedding_dim

    offs_d = tl.arange(0, BLOCK_DIM)
    d_mask = offs_d < embedding_dim
    mask = row_mask[:, None] & d_mask[None, :]

    vals = tl.load(emb_ptr + base[:, None] + offs_d[None, :], mask=mask, other=0.0)
    out = vals > 0.5
    tl.store(out_ptr + offs_row[:, None] * embedding_dim + offs_d[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        # Same nn.Embedding as the reference so the parameter layout (and, when the
        # harness aligns weights across models, the values) are identical.
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        total = shape.numel()
        x_flat = x.reshape(-1)
        out = torch.empty(total, self.embedding_dim, dtype=torch.bool, device=x.device)

        embedding_dim = self.embedding_dim
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        BLOCK_ROW = 16

        grid = (triton.cdiv(total, BLOCK_ROW),)
        _embedding_gt_kernel[grid](
            self.embedding.weight, x_flat, out,
            embedding_dim, total,
            BLOCK_DIM=BLOCK_DIM, BLOCK_ROW=BLOCK_ROW,
        )
        return out.reshape(shape + (embedding_dim,))
