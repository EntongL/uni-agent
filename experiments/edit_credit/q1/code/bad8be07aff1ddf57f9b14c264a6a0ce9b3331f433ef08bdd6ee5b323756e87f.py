import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    num_rows,
    embedding_dim,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_off = row_start + tl.arange(0, BLOCK_ROWS)
    dim_off = tl.arange(0, BLOCK_DIM)
    row_mask = row_off < num_rows

    idx = tl.load(indices_ptr + row_off, mask=row_mask, other=0)
    weight_row = weight_ptr + idx[:, None] * embedding_dim + dim_off[None, :]
    values = tl.load(weight_row, mask=row_mask[:, None], other=0.0)
    values = tl.abs(values)
    out_off = row_off[:, None] * embedding_dim + dim_off[None, :]
    tl.store(out_ptr + out_off, values, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.randn(num_embeddings, embedding_dim) * 0.02

    def forward(self, x):
        x = x.to(torch.long)
        num_rows = x.shape[0]
        out = torch.empty((num_rows, self.embedding_dim), dtype=self.weight.dtype, device=x.device)
        block_dim = triton.next_power_of_2(self.embedding_dim)
        block_rows = 8
        grid = ((num_rows + block_rows - 1) // block_rows,)
        _embedding_abs_kernel[grid](
            self.weight,
            x,
            out,
            num_rows,
            self.embedding_dim,
            BLOCK_ROWS=block_rows,
            BLOCK_DIM=block_dim,
        )
        return out
