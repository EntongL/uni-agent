import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(Xp, Yp, Op, NX, NY, TILE_X: tl.constexpr, TILE_Y: tl.constexpr):
    pid = tl.program_id(0)
    offs_x = tl.arange(0, TILE_X)
    offs_y = tl.arange(0, TILE_Y)
    sx = tl.sigmoid(Xp[offs_x % NX])
    sx = Xp[offs_x % NX] * sx
    sy = tl.sigmoid(Yp[offs_y % NY])
    sy = Yp[offs_y % NY] * sy
    out = sx[:, None] + sy[None, :]
    offs_o = (offs_x % NX)[:, None] * NY + (offs_y % NY)[None, :]
    Op[offs_o] = out


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        out = torch.empty((self.size_x, self.size_y), device=x.device, dtype=x.dtype)
        _silu_kernel[(1,)](x, y, out, self.size_x, self.size_y,
                           TILE_X=self.size_x, TILE_Y=self.size_y)
        return out
