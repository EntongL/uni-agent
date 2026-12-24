import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_logical_or_kernel(
    x_ptr, y_ptr, weight_ptr, out_ptr,
    M, N, D,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * BLOCK_M

    for n in range(0, N):
        rows = row_start + tl.arange(0, BLOCK_M)
        row_mask = rows < M

        x_idx = tl.load(x_ptr + rows * N + n, mask=row_mask, other=0)
        y_idx = tl.load(y_ptr + rows * N + n, mask=row_mask, other=0)

        for d_start in range(0, D, BLOCK_D):
            cols = d_start + tl.arange(0, BLOCK_D)
            col_mask = cols < D
            mask = row_mask[:, None] & col_mask[None, :]

            row_idx = tl.broadcast_to(rows[:, None], (BLOCK_M, BLOCK_D))
            col_idx = tl.broadcast_to(cols[None, :], (BLOCK_M, BLOCK_D))

            xv = tl.load(weight_ptr + x_idx[:, None] * D + col_idx, mask=mask, other=0.0)
            yv = tl.load(weight_ptr + y_idx[:, None] * D + col_idx, mask=mask, other=0.0)

            result = (xv != 0) | (yv != 0)
            tl.store(out_ptr + (row_idx * N + n) * D + col_idx,
                     result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size, padding_idx, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx, max_norm=max_norm)

    def forward(self, x, y):
        weight = self.embedding.weight
        M, N = x.shape
        D = weight.shape[1]
        out = torch.empty((M, N, D), dtype=weight.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_D = 32
        grid = (triton.cdiv(M, BLOCK_M),)
        _embedding_logical_or_kernel[grid](
            x, y, weight, out, M, N, D,
            BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
        )
        return out
