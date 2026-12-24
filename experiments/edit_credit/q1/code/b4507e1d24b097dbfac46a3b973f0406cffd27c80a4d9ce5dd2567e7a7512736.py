import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, HW, W, BHW, s0, s1, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs < BHW) & (offs % HW < W)
    b = offs // HW
    rem = offs % HW
    h = rem // W
    w = rem % W
    src = ((b * H + h - s0) * W + (w - s1 * W)) % HW
    v = tl.load(X + src, mask=mask)
    tl.store(Y + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        B, H, W = x.shape
        HW = H * W
        BHW = B * H * W
        s0, s1 = int(self.shift[0]), int(self.shift[1])
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(BHW, BLOCK_SIZE),)
        _roll_kernel[grid](x, y, HW, W, BHW, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return y
