import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_tril_kernel(x_ptr, out_ptr, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    col_start = tl.program_id(1) * BLOCK_N

    rows = row_start + tl.arange(0, BLOCK_M)
    cols = col_start + tl.arange(0, BLOCK_N)

    x_block = tl.load(x_ptr + rows[:, None] * N + cols[None, :])
    x_ceil = tl.ceil(x_block)
    mask = cols[None, :] <= rows[:, None]
    y = tl.where(mask, x_ceil, 0)
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _ceil_tril_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
