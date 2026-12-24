import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_transpose_kernel(x_ptr, y_ptr, M, N, R,
                            BM: tl.constexpr, BN: tl.constexpr):
    # x is (M, N) row-major. y is (N, M) row-major.
    # Fixed grid of programs; each program loops over row tiles of size R.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    n_tiles = tl.cdiv(M, R)

    offs_n = tl.arange(0, BN)
    nmask = offs_n < N

    for i in range(pid, n_tiles, npg):
        offs_m = i * R + tl.arange(0, BM)
        mmask = offs_m < M

        # Load tile of x: shape (BM, BN)
        x_ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
        x = tl.load(x_ptrs, mask=mmask[:, None] & nmask[None, :], other=0.0)

        # torch.round on this device rounds half away from zero.
        xr = tl.where(x >= 0.0, tl.floor(x + 0.5), tl.ceil(x - 0.5))

        # Transpose: y[offs_n, offs_m] = x[offs_m, offs_n]
        y_ptrs = y_ptr + offs_n[:, None] * M + offs_m[None, :]
        tl.store(y_ptrs, tl.trans(xr), mask=nmask[:, None] & mmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty((N, M), device=x.device, dtype=x.dtype)

        BM = 32  # constexpr block row width (covers M)
        BN = 32  # constexpr block col width (covers N)
        R = 1    # rows processed per tile iteration
        n_tiles = triton.cdiv(M, R)
        npg = 16  # fixed grid of programs; loop tiles via num_programs(0)
        grid = (npg,)
        _round_transpose_kernel[grid](x, y, M, N, R, BM=BM, BN=BN)
        return y
