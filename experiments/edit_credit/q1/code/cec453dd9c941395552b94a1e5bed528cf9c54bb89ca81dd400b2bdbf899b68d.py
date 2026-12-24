import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    total_rows,
    embedding_dim,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offsets = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    row_mask = row_offsets < total_rows
    dim_mask = dim_offsets < embedding_dim
    idx = tl.load(x_ptr + row_offsets, mask=row_mask, other=0)
    emb = tl.load(
        weight_ptr + idx[:, None] * embedding_dim + dim_offsets[None, :],
        mask=row_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )
    result = (emb > 0.5).to(tl.float32)
    tl.store(
        out_ptr + row_offsets[:, None] * embedding_dim + dim_offsets[None, :],
        result,
        mask=row_mask[:, None] & dim_mask[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len = x.shape
        total_rows = batch * seq_len
        out = torch.empty((batch, seq_len, self._embedding_dim), dtype=torch.float32, device=x.device)
        BLOCK_ROWS = 16
        BLOCK_DIM = 300
        grid = ((total_rows + BLOCK_ROWS - 1) // BLOCK_ROWS,)
        _embedding_gt_kernel[grid](
            x,
            self.embedding.weight,
            out,
            total_rows,
            self._embedding_dim,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out > 0.5
