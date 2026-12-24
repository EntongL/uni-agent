import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _silu_sum_kernel(X, Y, Out, size_x, size_y, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    bx = pid_x * BLOCK_X
    by = pid_y * BLOCK_Y
    off_x = bx + tl.arange(0, BLOCK_X)
    off_y = by + tl.arange(0, BLOCK_Y)
    mask_x = off_x < size_x
    mask_y = off_y < size_y
    mask = mask_x[:, None] & mask_y[None, :]
    x = tl.load(X + off_x, mask=mask_x, other=0.0)
    y = tl.load(Y + off_y, mask=mask_y, other=0.0)
    xcol = _silu(x)[:, None]
    yrow = _silu(y)[None, :]
    out = xcol + yrow
    tl.store(Out + off_x[:, None] * size_y + off_y[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty((self.size_x, self.size_y), dtype=x.dtype, device=x.device)
        BLOCK_X = 64
        BLOCK_Y = 64
        grid = (triton.cdiv(self.size_x, BLOCK_X), triton.cdiv(self.size_y, BLOCK_Y))
        _silu_sum_kernel[grid](x, y, out, self.size_x, self.size_y, BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y)
        return out
