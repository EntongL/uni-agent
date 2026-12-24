import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y,
                 B, H, W,
                 s0, s1,
                 BLOCK_SIZE: tl.constexpr):
    # One program per (b, h) row, block over the full W (W % BLOCK_SIZE == 0).
    b = tl.program_id(0)
    h = tl.program_id(1)
    col = tl.program_id(2) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # out(b,h,w) = in((b-s0)%B, (h-s1)%H, w)
    sb = (b - s0) % B
    sh = (h - s1) % H

    src = sb * (H * W) + sh * W + col
    x = tl.load(X + src)
    tl.store(Y + (b * H + h) * W + col, x)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        s0 = self.shift[0]
        s1 = self.shift[1]
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (B, H, W // BLOCK_SIZE)
        _roll_kernel[grid](x, out, B, H, W, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return out
