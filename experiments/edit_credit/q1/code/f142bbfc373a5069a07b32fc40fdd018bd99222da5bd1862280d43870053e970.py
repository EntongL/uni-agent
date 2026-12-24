import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_kernel(x, out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_start = tl.program_id(0)
    col_start = tl.program_id(1)
    batch = tl.program_id(2)

    offs_m = row_start * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = col_start * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptr = x + batch * M * N
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    vals = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask)
    # keep lower triangle: row index >= col index
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    vals = tl.where(tril_mask, vals, 0)
    tl.store(out + batch * M * N + offs_m[:, None] * N + offs_n[None, :], vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        M = x.shape[1]
        N = x.shape[2]
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), batch)
        _tril_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
