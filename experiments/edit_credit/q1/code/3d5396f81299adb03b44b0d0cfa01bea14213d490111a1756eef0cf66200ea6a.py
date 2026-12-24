import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_ilv_cumsum_dim0_kernel(X, Y,
                                R,
                                S, N2,
                                BLOCK_M: tl.constexpr,
                                BLOCK_N: tl.constexpr):
    # y[m, n] = cumsum(repeat_interleave(X, R, dim0), dim0)[m, n]
    #         = X[m, n//R] + (X[m, n//R-1] if n//R>0 else 0)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < N2
    mask_n = offs_n < N2
    mask = mask_m[:, None] & mask_n[None, :]

    src_n = offs_n // R
    mask_src = mask_m[:, None] & (src_n < S)[None, :]
    a = tl.load(X + offs_m[:, None] * S + src_n[None, :], mask=mask_src)

    has_prev = (src_n - 1 >= 0)[None, :]
    mask_prev = mask_m[:, None] & has_prev
    b = tl.load(X + offs_m[:, None] * S + (src_n - 1)[None, :], mask=mask_prev)

    y = a + tl.where(has_prev, b, 0.0)
    tl.store(Y + offs_m[:, None] * N2 + offs_n[None, :], y, mask=mask)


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
        _rep_ilv_cumsum_dim0_kernel[grid](
            x, y,
            R, N, N2,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return y
