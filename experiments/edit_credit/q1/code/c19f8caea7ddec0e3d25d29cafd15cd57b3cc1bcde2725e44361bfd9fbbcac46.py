import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    idx_ptr, weight_ptr, out_ptr,
    embedding_dim, num_rows,
    BLOCK_ROWS: tl.constexpr, BLOCK_DIM: tl.constexpr,
):
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_mask = (row_start + tl.arange(0, BLOCK_ROWS)) < num_rows
    rows = row_start + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_DIM)
    col_mask = cols < embedding_dim
    idx = tl.load(idx_ptr + rows, mask=row_mask, other=0)
    # weight row for each idx
    w_ptrs = weight_ptr + idx[:, None] * embedding_dim + cols[None, :]
    w_mask = row_mask[:, None] & col_mask[None, :]
    vals = tl.load(w_ptrs, mask=w_mask, other=0.0)
    result = (vals > 0.5).to(out_ptr.dtype.element_ty)
    out_ptrs = out_ptr + rows[:, None] * embedding_dim + cols[None, :]
    tl.store(out_ptrs, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.padding_idx = padding_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape + (self.embedding_dim,), device=x.device, dtype=torch.bool)
        num_rows = x.numel()
        BLOCK_ROWS = 32
        grid = ((num_rows + BLOCK_ROWS - 1) // BLOCK_ROWS,)
        _embedding_gt_kernel[grid](
            x, self.embedding.weight, out,
            self.embedding_dim, num_rows,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_DIM=self.embedding_dim,
        )
        return out
