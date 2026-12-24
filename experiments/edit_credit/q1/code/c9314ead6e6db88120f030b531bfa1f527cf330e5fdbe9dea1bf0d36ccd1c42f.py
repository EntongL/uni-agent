import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_kernel(x, out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # each program handles one (batch_row_block, col_block) within one 2D matrix
    row_block_start = tl.program_id(0)
    col_block_start = tl.program_id(1)
    batch = tl.program_id(2)

    row_start = row_block_start * BLOCK_M
    col_start = col_block_start * BLOCK_N

    rows = row_start + tl.arange(0, BLOCK_M)
    cols = col_start + tl.arange(0, BLOCK_N)

    x_base = x + batch * M * N
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    vals = tl.load(x_base + rows[:, None] * N + cols[None, :], mask=mask)
    tril_mask = rows[:, None] >= cols[None, :]
    vals = tl.where(tril_mask, vals, 0)
    tl.store(out + batch * M * N + rows[:, None] * N + cols[None, :], vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.M = input_shape[0]
        self.N = input_shape[1]

    def forward(self, x):
        B = x.shape[0]
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(self.M, BLOCK_M), triton.cdiv(self.N, BLOCK_N), B)
        _tril_kernel[grid](x, out, self.M, self.N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
