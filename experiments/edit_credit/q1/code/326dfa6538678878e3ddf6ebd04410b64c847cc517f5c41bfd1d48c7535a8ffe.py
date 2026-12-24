import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_meshgrid_kernel(Xp, Yp, Op, NX: tl.constexpr, NY: tl.constexpr):
    offs_x = tl.arange(0, NX)
    offs_y = tl.arange(0, NY)
    x = tl.load(Xp + offs_x)
    sx = x / (1.0 + tl.exp(-x))
    yy = tl.load(Yp + offs_y)
    sy = yy / (1.0 + tl.exp(-yy))
    out = sx[:, None] + sy[None, :]
    offs_o = offs_x[:, None] * NY + offs_y[None, :]
    tl.store(Op + offs_o, out)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        out = torch.empty((self.size_x, self.size_y), device=x.device, dtype=x.dtype)
        _silu_meshgrid_kernel[(1,)](x, y, out, NX=self.size_x, NY=self.size_y)
        return out
