import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim0_kernel(
    X, OUT,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program handles BLOCK_N consecutive columns and ALL M rows.
    # cumsum is taken along axis 0 (the row / dim-0 axis).
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)

    row_mask = offs_m < M
    col_mask = offs_n < N
    mask = row_mask[:, None] & col_mask[None, :]

    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)

    # masked rows are at the tail (offs_m >= M); they only ever appear after
    # every valid row, so they never corrupt the prefix sums of valid rows.
    cs = tl.cumsum(x, 0)

    optrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optrs, cs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = int(triton.next_power_of_2(M))
        BLOCK_N = 64
        grid = (triton.cdiv(N, BLOCK_N),)
        _cumsum_dim0_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
