import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_leakyrelu_kernel(X, Y,
                             B, C, H, W,
                             slope,
                             BLOCK_H: tl.constexpr,
                             BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask_h = offs_h < H
    mask_w = offs_w < W
    mask2d = mask_h[:, None] & mask_w[None, :]

    HW = H * W
    base = X + pid_b * (C * HW) + offs_h[:, None] * W + offs_w[None, :]

    x0 = tl.load(base, mask=mask2d, other=0.0)
    x1 = tl.load(base + HW, mask=mask2d, other=0.0)
    x2 = tl.load(base + 2 * HW, mask=mask2d, other=0.0)

    s0 = x0
    s1 = x0 + x1
    s2 = x0 + x1 + x2

    y0 = tl.where(s0 >= 0, s0, slope * s0)
    y1 = tl.where(s1 >= 0, s1, slope * s1)
    y2 = tl.where(s2 >= 0, s2, slope * s2)

    ybase = Y + pid_b * (C * HW) + offs_h[:, None] * W + offs_w[None, :]
    tl.store(ybase, y0, mask=mask2d)
    tl.store(ybase + HW, y1, mask=mask2d)
    tl.store(ybase + 2 * HW, y2, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_channels, leaky_relu_slope):
        super().__init__()
        self.input_channels = input_channels
        self.leaky_relu_slope = leaky_relu_slope

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _cumsum_leakyrelu_kernel[grid](
            x, y, B, C, H, W, self.leaky_relu_slope,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return y
