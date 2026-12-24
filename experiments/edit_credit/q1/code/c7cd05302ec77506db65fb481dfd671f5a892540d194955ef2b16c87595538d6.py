import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_ilv_cumsum_kernel(X, Y,
                           R,
                           S, R2,
                           BLOCK_M: tl.constexpr,
                           BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # output row m came from input row (m // R); output col n maps to input col n
    src_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    src_m = src_m // R
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) < (R2 // R)
    mask_n = offs_n < S
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + src_m[:, None] * S + offs_n[None, :], mask=mask)

    # cumsum along the output column axis (the repeat_interleave dim)
    c = tl.cumsum(x, axis=1)
    tl.store(Y + (pid_m * BLOCK_M + tl.arange(0, BLOCK_M))[:, None] * R2 + offs_n[None, :],
             c, mask=mask)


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
        y = torch.empty((N2, M), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 16
        grid = (triton.cdiv(N2, BLOCK_M), triton.cdiv(M, BLOCK_N))
        _rep_ilv_cumsum_kernel[grid](
            x, y,
            R, N, N2,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return y
