import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y,
                 B, H, W,
                 s0, s1,
                 BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK_SIZE

    # out(b,h,w) = in((b-s0)%B, (h-s1)%H, w)
    sb = (row // H - s0) % B
    sh = (row % H - s1) % H

    offs = col0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    src = sb * (H * W) + sh * W + offs
    x = tl.load(X + src, mask=mask)
    tl.store(Y + row * W + offs, x, mask=mask)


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
        nblocks = triton.cdiv(W, BLOCK_SIZE)
        grid = (B * H, nblocks)
        _roll_kernel[grid](x, out, B, H, W, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return out
