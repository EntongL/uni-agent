import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_meshgrid_kernel(x_ptr, y_ptr, out_ptr,
                          SX, SY,
                          BLOCK_SX: tl.constexpr, BLOCK_SY: tl.constexpr):
    pid = tl.program_id(0)
    offs_x = tl.arange(0, BLOCK_SX)
    offs_y = tl.arange(0, BLOCK_SY)

    mask_x = offs_x < SX
    mask_y = offs_y < SY
    mask = mask_x[:, None] & mask_y[None, :]

    xv = tl.load(x_ptr + offs_x, mask=mask_x, other=0.0)
    yv = tl.load(y_ptr + offs_y, mask=mask_y, other=0.0)

    silu_x = xv / (1.0 + tl.exp(-xv))
    silu_y = yv / (1.0 + tl.exp(-yv))

    out = silu_x[:, None] + silu_y[None, :]
    tl.store(out_ptr + offs_x[:, None] * SY + offs_y[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        SX = x.shape[0]
        SY = y.shape[0]
        out = torch.empty((SX, SY), device=x.device, dtype=x.dtype)

        BLOCK_SX = triton.next_power_of_2(max(1, SX))
        BLOCK_SY = triton.next_power_of_2(max(1, SY))

        _silu_meshgrid_kernel[(1,)](
            x, y, out, SX, SY,
            BLOCK_SX=BLOCK_SX, BLOCK_SY=BLOCK_SY,
        )
        return out
