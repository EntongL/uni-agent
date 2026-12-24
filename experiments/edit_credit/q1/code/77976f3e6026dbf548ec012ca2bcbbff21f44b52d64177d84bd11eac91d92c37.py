import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _meshgrid_silu_kernel(
    X_ptr, Y_ptr, Out_ptr,
    Nx, Ny,
    BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_X + tl.arange(0, BLOCK_X)
    rn = pid_n * BLOCK_Y + tl.arange(0, BLOCK_Y)

    xm = tl.load(X_ptr + rm)          # shape (BLOCK_X,)
    yn = tl.load(Y_ptr + rn)          # shape (BLOCK_Y,)

    sx = _silu(xm)                    # (BLOCK_X,)
    sy = _silu(yn)                    # (BLOCK_Y,)

    out = sx[:, None] + sy[None, :]   # (BLOCK_X, BLOCK_Y)

    offs = rm[:, None] * Ny + rn[None, :]
    tl.store(Out_ptr + offs, out)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        Nx = x.shape[0]
        Ny = y.shape[0]
        out = torch.empty((Nx, Ny), device=x.device, dtype=x.dtype)

        BLOCK_X = 32
        BLOCK_Y = 32
        grid = (triton.cdiv(Nx, BLOCK_X), triton.cdiv(Ny, BLOCK_Y))
        _meshgrid_silu_kernel[grid](
            x, y, out, Nx, Ny,
            BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y,
        )
        return out
