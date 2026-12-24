import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_cumsum_kernel(X, Y,
                                     R, R2,
                                     S,
                                     M, N,
                                     BLOCK_M: tl.constexpr,
                                     BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    src_n = offs_n // R
    mask_src = mask_m[:, None] & (src_n < S)[None, :]

    x = tl.load(X + offs_m[:, None] * S + src_n[None, :], mask=mask_src)

    # exclusive column-major carry-in from the previous output column
    prev_col = tl.load(Y + offs_m[:, None] * R2 + (offs_n - 1)[None, :],
                       mask=mask, other=0.0)
    first = (offs_n == 0)[None, :]
    carry = tl.where(first, 0.0, prev_col)
    carry_in = tl.sum(tl.where(mask_m[:, None], carry, 0.0), axis=0)

    c = tl.cumsum(x, axis=0) + carry_in[None, :]
    tl.store(Y + offs_m[:, None] * R2 + offs_n[None, :], c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape
        R = self.repeats
        N2 = N * R
        x = x.contiguous()
        y = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N2, BLOCK_N))
        _repeat_interleave_cumsum_kernel[grid](
            x, y,
            R, N2,
            N,
            M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return y
