import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y, B, H, W, s0, s1, BLK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid % H
    b = pid // H

    i0 = (b - s0) % B
    i1 = (row - s1) % H

    offs = tl.arange(0, BLK)
    mask = offs < W

    src = X + (i0 * H + i1) * W + offs
    val = tl.load(src, mask=mask)

    dst = Y + (b * H + row) * W + offs
    tl.store(dst, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
        y = torch.empty_like(x)

        BLK = triton.next_power_of_2(W)
        grid = (B * H,)
        _roll3d_kernel[grid](x, y, B, H, W, s0, s1, BLK=BLK)
        return y
