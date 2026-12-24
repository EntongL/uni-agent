import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _meshgrid_silu_kernel(
    x_ptr, y_ptr, out_ptr,
    X, Y,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # row index (over y), col index (over x)
    row_ok = offs_m < Y
    col_ok = offs_n < X

    xv = tl.load(x_ptr + offs_n, mask=col_ok, other=0.0)
    yv = tl.load(y_ptr + offs_m, mask=row_ok, other=0.0)

    sx = _silu(xv)
    sy = _silu(yv)

    out = tl.broadcast_to(sx[None, :], (BLOCK_M, BLOCK_N)) + tl.broadcast_to(sy[:, None], (BLOCK_M, BLOCK_N))

    optr = out_ptr + offs_m[:, None] * X + offs_n[None, :]
    tl.store(optr, out, mask=row_ok[:, None] & col_ok[None, :])


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        X = x.shape[0]
        Y = y.shape[0]
        out = torch.empty((Y, X), dtype=x.dtype, device=x.device)
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(Y, BLOCK_M), triton.cdiv(X, BLOCK_N))
        _meshgrid_silu_kernel[grid](x, y, out, X, Y, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
