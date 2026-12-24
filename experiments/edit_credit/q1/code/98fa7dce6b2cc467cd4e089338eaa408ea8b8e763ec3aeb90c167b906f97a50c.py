import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_logical_or_kernel(
    x_ptr, y_ptr, weight_ptr, out_ptr,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per_block = tl.cdiv(M, BLOCK_M)
    row_start = pid * BLOCK_M
    row_end = tl.minimum(row_start + BLOCK_M, M)

    for n_start in range(0, N, BLOCK_N):
        n_end = tl.minimum(n_start + BLOCK_N, N)
        rows = tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_N)
        row_mask = rows < (row_end - row_start)
        col_mask = cols < (n_end - n_start)
        mask = row_mask[:, None] & col_mask[None, :]

        r = row_start + rows
        c = n_start + cols

        x_idx = tl.load(x_ptr + r * N + c, mask=mask, other=0)
        y_idx = tl.load(y_ptr + r * N + c, mask=mask, other=0)

        xv = tl.load(weight_ptr + x_idx * N + c, mask=mask, other=0.0)
        yv = tl.load(weight_ptr + y_idx * N + c, mask=mask, other=0.0)

        result = (xv != 0) | (yv != 0)
        tl.store(out_ptr + r * N + c, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size, padding_idx, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx, max_norm=max_norm)

    def forward(self, x, y):
        weight = self.embedding.weight
        out = torch.empty_like(weight.new_empty(x.shape, dtype=weight.dtype))
        M, N = x.shape
        BLOCK_M = 16
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M),)
        _embedding_logical_or_kernel[grid](
            x, y, weight, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
