import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _meshgrid_silu_kernel(X, Y, OUT, SX, SY,
                          BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    mask_i = offs_i < SX
    mask_j = offs_j < SY

    x_i = tl.load(X + offs_i, mask=mask_i, other=0.0)
    y_j = tl.load(Y + offs_j, mask=mask_j, other=0.0)

    sx_i = _silu(x_i)            # [BLOCK_I]
    sy_j = _silu(y_j)            # [BLOCK_J]

    tile = sx_i[:, None] + sy_j[None, :]   # meshgrid: grid_x(i) + grid_y(j)

    out_ptrs = OUT + offs_i[:, None] * SY + offs_j[None, :]
    tl.store(out_ptrs, tile, mask=mask_i[:, None] & mask_j[None, :])


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        SX = x.shape[0]
        SY = y.shape[0]
        out = torch.empty((SX, SY), device=x.device, dtype=x.dtype)

        BLOCK_I = 64
        BLOCK_J = 64
        grid = (triton.cdiv(SX, BLOCK_I), triton.cdiv(SY, BLOCK_J))
        _meshgrid_silu_kernel[grid](x, y, out, SX, SY,
                                    BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
