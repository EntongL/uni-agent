import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _meshgrid_silu_kernel(x_ptr, y_ptr, out_ptr,
                          SX, SY,
                          BLOCK_SX: tl.constexpr, BLOCK_SY: tl.constexpr):
    offs_x = tl.arange(0, BLOCK_SX)
    offs_y = tl.arange(0, BLOCK_SY)

    mask_x = offs_x < SX
    mask_y = offs_y < SY

    xv = tl.load(x_ptr + offs_x, mask=mask_x, other=0.0)
    yv = tl.load(y_ptr + offs_y, mask=mask_y, other=0.0)

    sx = _silu(xv)
    sy = _silu(yv)

    out = sx[:, None] + sy[None, :]

    out_offs = offs_x[:, None] * SY + offs_y[None, :]
    mask2d = mask_x[:, None] & mask_y[None, :]
    tl.store(out_ptr + out_offs, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        SX = x.numel()
        SY = y.numel()
        out = torch.empty((SX, SY), dtype=x.dtype, device=x.device)

        BLOCK_SX = triton.next_power_of_2(max(1, SX))
        BLOCK_SY = triton.next_power_of_2(max(1, SY))

        _meshgrid_silu_kernel[(1,)](
            x, y, out, SX, SY,
            BLOCK_SX=BLOCK_SX, BLOCK_SY=BLOCK_SY,
        )
        return out
