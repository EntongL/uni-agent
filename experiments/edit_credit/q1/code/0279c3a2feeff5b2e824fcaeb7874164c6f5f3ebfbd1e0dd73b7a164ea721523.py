import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(X, Y, OUT, sx, sy, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    offs_x = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
    offs_y = pid_y * BLOCK_Y + tl.arange(0, BLOCK_Y)
    mx = offs_x < sx
    my = offs_y < sy

    xv = tl.load(X + offs_x, mask=mx, other=0.0)
    yv = tl.load(Y + offs_y, mask=my, other=0.0)

    sxv = xv / (1.0 + tl.exp(-xv))
    syv = yv / (1.0 + tl.exp(-yv))

    out = sxv[:, None] + syv[None, :]
    out_ptrs = OUT + offs_x[:, None] * sy + offs_y[None, :]
    tl.store(out_ptrs, out, mask=mx[:, None] & my[None, :])


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.silu = nn.SiLU()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        sx = x.shape[0]
        sy = y.shape[0]
        out = torch.empty((sx, sy), device=x.device, dtype=x.dtype)

        BLOCK_X = 128
        BLOCK_Y = 128
        grid = (triton.cdiv(sx, BLOCK_X), triton.cdiv(sy, BLOCK_Y))
        _silu_kernel[grid](x, y, out, sx, sy, BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y)
        return out
