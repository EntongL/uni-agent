import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sin_kernel(x_ptr, y_ptr, out_ptr,
                         size_x, size_y,
                         BLOCK_SX: tl.constexpr, BLOCK_SY: tl.constexpr):
    pid_sx = tl.program_id(0)
    pid_sy = tl.program_id(1)

    offs_sx = pid_sx * BLOCK_SX + tl.arange(0, BLOCK_SX)
    offs_sy = pid_sy * BLOCK_SY + tl.arange(0, BLOCK_SY)

    mask_sx = offs_sx < size_x
    mask_sy = offs_sy < size_y

    # load x[i] for each row i, broadcast along y
    x_vals = tl.load(x_ptr + offs_sx, mask=mask_sx, other=0.0)  # [BLOCK_SX]
    # load y[j] for each col j, broadcast along x
    y_vals = tl.load(y_ptr + offs_sy, mask=mask_sy, other=0.0)  # [BLOCK_SY]

    sin_x = tl.sin(x_vals)  # [BLOCK_SX]
    sin_y = tl.sin(y_vals)  # [BLOCK_SY]

    # result[i, j] = sin_x[i] + sin_y[j]
    res = sin_x[:, None] + sin_y[None, :]  # [BLOCK_SX, BLOCK_SY]

    out_offs = offs_sx[:, None] * size_y + offs_sy[None, :]
    mask_2d = mask_sx[:, None] & mask_sy[None, :]
    tl.store(out_ptr + out_offs, res, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        size_x = x.shape[0]
        size_y = y.shape[0]
        out = torch.empty((size_x, size_y), device=x.device, dtype=x.dtype)

        BLOCK_SX = triton.next_power_of_2(size_x)
        BLOCK_SY = triton.next_power_of_2(size_y)

        grid = (triton.cdiv(size_x, BLOCK_SX), triton.cdiv(size_y, BLOCK_SY))
        _meshgrid_sin_kernel[grid](x, y, out, size_x, size_y,
                                   BLOCK_SX=BLOCK_SX, BLOCK_SY=BLOCK_SY)
        return out
