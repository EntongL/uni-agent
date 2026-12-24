import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    weight_ptr,
    idx_ptr,
    out_ptr,
    embedding_dim,
    total,
    BLOCK_DIM: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    row0 = tl.program_id(0) * BLOCK_ROW
    col0 = tl.program_id(1) * BLOCK_DIM

    cols = col0 + tl.arange(0, BLOCK_DIM)
    col_mask = cols < embedding_dim

    for r in range(0, BLOCK_ROW):
        row = row0 + r
        if row < total:
            idx = tl.load(idx_ptr + row)
            vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=col_mask, other=0.0)
            res = vals > 0.5
            tl.store(out_ptr + row * embedding_dim + cols, res, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        total = x.numel()
        BLOCK_DIM = 32
        BLOCK_ROW = 4
        grid = (triton.cdiv(total, BLOCK_ROW), triton.cdiv(weight.shape[1], BLOCK_DIM))
        _embedding_gt_kernel[grid](
            weight,
            x,
            out,
            weight.shape[1],
            total,
            BLOCK_DIM=BLOCK_DIM,
            BLOCK_ROW=BLOCK_ROW,
        )
        return out
