import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    indices_ptr, weight_ptr, out_ptr, num_rows, embedding_dim,
    BLOCK_ROWS: tl.constexpr, BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    idx = tl.load(indices_ptr + row)
    row_base = idx.to(tl.int64) * embedding_dim
    row_off = col * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    row_mask = row_off < embedding_dim
    values = tl.load(weight_ptr + row_base + row_off, mask=row_mask, other=0.0)
    result = tl.abs(values)
    out_off = row * embedding_dim + row_off
    tl.store(out_ptr + out_off, result, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.nn.Parameter(torch.empty(num_embeddings, embedding_dim))

    def forward(self, x):
        x = x.reshape(-1)
        num_rows = x.shape[0]
        out = torch.empty((num_rows, self.embedding_dim), device=x.device, dtype=self.weight.dtype)
        block_rows = 1
        block_dim = triton.next_power_of_2(self.embedding_dim)
        grid = (num_rows, self.embedding_dim // block_dim)
        _embedding_abs_kernel[grid](x, self.weight, out, num_rows, self.embedding_dim,
                                    BLOCK_ROWS=block_rows, BLOCK_DIM=block_dim)
        return out
