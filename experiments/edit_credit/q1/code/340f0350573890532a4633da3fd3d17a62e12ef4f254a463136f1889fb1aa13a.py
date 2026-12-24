import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, M, N, diagonal,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    # global column index relative to row for triu condition
    # element (i, j) kept if j - i >= diagonal  =>  j >= i + diagonal
    col_global = offs_n[None, :]
    row_global = offs_m[:, None]
    triu_mask = (col_global - row_global) >= diagonal
    keep = mask & triu_mask
    vals = tl.load(x_ptr + row_global * N + col_global, mask=mask, other=0)
    result = tl.where(keep, vals, 0)
    # remainder with 3 (torch.remainder: sign of divisor, i.e. positive mod)
    rem = tl.math.fmod(result, 3)
    # torch.remainder: ((a % b) + b) % b for proper semantics
    rem = tl.where(rem < 0, rem + 3, rem)
    tl.store(out_ptr + row_global * N + col_global, rem, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (M // BLOCK_M, N // BLOCK_N)
        _triu_remainder_kernel[grid](
            x, out, M, N, self.diagonal,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
