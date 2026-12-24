import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Y, B, H, W, BLOCK_H: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = pid_bh // W
    h = pid_bh % W

    offs = pid_w * H + h * W
    base = offs

    mrow = b * H * W
    xptr = X + mrow + base

    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < H
    x = tl.load(xptr + offs_h, mask=mask, other=float("-inf"))

    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, 0)
    sm = e / s
    y = tl.exp(sm)

    tl.store(Y + mrow + base + offs_h, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        _softmax_exp_kernel[(B * W, W)](x, y, B, H, W, BLOCK_H=BLOCK_H)
        return y
