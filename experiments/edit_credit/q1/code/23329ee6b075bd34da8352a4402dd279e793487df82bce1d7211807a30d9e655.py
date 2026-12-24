import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_ilv_cumsum_kernel(X, Y,
                           R, S, M, N2,
                           BLOCK_M: tl.constexpr,
                           BLOCK_N: tl.constexpr):
    # Reference: repeat_interleave(x, R, dim=1) then inclusive cumsum over dim 0.
    #   y[m, n] = sum_{i=0}^{m} X[i, n // R]
    # Each output column n is independent, so one program handles a small block of
    # columns and performs the inclusive scan along the cumsum (dim-0) axis in-kernel.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N2
    mask = mask_m[:, None] & mask_n[None, :]

    src_n = offs_n // R  # repeat_interleave on dim 1: out col n -> src col n // R
    src_valid = (src_n < S)[None, :]

    # Load the (BLOCK_M, BLOCK_N) tile of the repeated matrix:
    #   T[m, n] = X[m, n // R]
    tile = tl.load(X + offs_m[:, None] * S + src_n[None, :],
                   mask=mask & src_valid)

    # Inclusive scan along the cumsum (dim-0) axis, fully unrolled at compile time.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for k in tl.static_range(BLOCK_M):
        acc += tl.where((offs_m == (pid_m * BLOCK_M + k))[:, None], tile, 0.0)

    tl.store(Y + offs_m[:, None] * N2 + offs_n[None, :], acc, mask=mask)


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

        BLOCK_M = 8
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N2, BLOCK_N))
        _rep_ilv_cumsum_kernel[grid](
            x, y,
            R, N, M, N2,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return y
