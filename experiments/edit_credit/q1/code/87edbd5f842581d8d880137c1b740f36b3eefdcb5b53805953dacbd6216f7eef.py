import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    idx_ptr, weight_ptr, out_ptr,
    embedding_dim, num_rows,
    ROWS_PER_BLOCK: tl.constexpr, COLS_PER_BLOCK: tl.constexpr,
):
    row0 = tl.program_id(0) * ROWS_PER_BLOCK
    row_off = tl.arange(0, ROWS_PER_BLOCK)
    row_mask = row_off < (num_rows - row0)
    idx = tl.load(idx_ptr + row0 + row_off, mask=row_mask, other=0)
    cols = tl.arange(0, COLS_PER_BLOCK)
    col_mask = cols < embedding_dim
    values = tl.load(weight_ptr + idx[:, None] * embedding_dim + cols[None, :],
                     mask=row_mask[:, None] & col_mask[None, :], other=0.0)
    result = values > 0.5
    tl.store(out_ptr + (row0 + row_off)[:, None] * embedding_dim + cols[None, :],
             result, mask=row_mask[:, None] & col_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self._embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], x.shape[1]), dtype=torch.bool, device=x.device)
        weight = self.embedding.weight
        num_rows = x.shape[0] * x.shape[1]
        ROWS_PER_BLOCK = 16
        grid = ((num_rows + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK,)
        _embedding_gt_kernel[grid](
            x, weight, out,
            self._embedding_dim, num_rows,
            ROWS_PER_BLOCK=ROWS_PER_BLOCK, COLS_PER_BLOCK=320,
        )
        return out
