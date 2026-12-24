import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(X, Y, OUT, SX, SY,
                 BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    x_off = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
    y_off = pid_y * BLOCK_Y + tl.arange(0, BLOCK_Y)

    mask_x = x_off < SX
    mask_y = y_off < SY

    xv = tl.load(X + x_off, mask=mask_x, other=0.0)
    yv = tl.load(Y + y_off, mask=mask_y, other=0.0)

    # silu(t) = t * sigmoid(t) = t / (1 + exp(-t))
    sx = xv / (1.0 + tl.exp(-xv))
    sy = yv / (1.0 + tl.exp(-yv))

    out = sx[:, None] + sy[None, :]

    out_off = x_off[:, None] * SY + y_off[None, :]
    mask = mask_x[:, None] & mask_y[None, :]
    tl.store(OUT + out_off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        sx = self.size_x
        sy = self.size_y
        dev = x.device
        dtype = x.dtype

        xb = x.contiguous()
        yb = y.contiguous()

        out = torch.empty((sx, sy), device=dev, dtype=dtype)

        BLOCK_X = 32
        BLOCK_Y = 64
        gx = triton.cdiv(sx, BLOCK_X)
        gy = triton.cdiv(sy, BLOCK_Y)

        _silu_kernel[(gx, gy)](xb, yb, out, sx, sy,
                               BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y)

        return out
