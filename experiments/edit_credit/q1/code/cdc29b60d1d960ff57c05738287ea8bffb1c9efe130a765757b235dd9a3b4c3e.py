import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_kernel(x, out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x: (batch, M, N), out: (batch, M, N)
    batch_idx = tl.program_id(0)
    block_m = tl.program_id(1)
    block_n = tl.program_id(2)

    offs_m = block_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptr = x + batch_idx * M * N + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    vals = tl.load(x_ptr, mask=mask)
    # lower triangle: keep where row >= col
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    vals = tl.where(tril_mask, vals, 0)
    out_ptr = out + batch_idx * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        batch, M, N = x.shape
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (batch, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
