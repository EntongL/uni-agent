import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr, indices_ptr, out_ptr,
    embedding_dim, n_rows,
    BLOCK_DIM: tl.constexpr, BLOCK_ROWS: tl.constexpr,
):
    row0 = tl.program_id(0) * BLOCK_ROWS
    row_idx = row0 + tl.arange(0, BLOCK_ROWS)
    row_mask = row_idx < n_rows
    cols = tl.arange(0, BLOCK_DIM)
    col_mask = cols < embedding_dim
    idx = tl.load(indices_ptr + row_idx, mask=row_mask, other=0)
    # gather rows from weight table
    vals = tl.load(weight_ptr + idx[:, None] * embedding_dim + cols[None, :],
                   mask=row_mask[:, None] & col_mask[None, :], other=0.0)
    out = tl.abs(vals)
    tl.store(out_ptr + row_idx[:, None] * embedding_dim + cols[None, :], out,
             mask=row_mask[:, None] & col_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer('weight', torch.empty(num_embeddings, embedding_dim))
        self.weight.data.normal_()

    def forward(self, x):
        out = torch.empty(x.shape + (self.embedding_dim,),
                          dtype=self.weight.dtype, device=x.device)
        n_rows = x.numel()
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        BLOCK_ROWS = 16
        grid = (triton.cdiv(n_rows, BLOCK_ROWS),)
        _embedding_abs_kernel[grid](
            self.weight, x.reshape(-1), out,
            self.embedding_dim, n_rows,
            BLOCK_DIM=BLOCK_DIM, BLOCK_ROWS=BLOCK_ROWS,
        )
        return out
