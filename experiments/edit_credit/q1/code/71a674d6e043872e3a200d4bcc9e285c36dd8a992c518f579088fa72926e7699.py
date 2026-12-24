import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Y, W, BLOCK_H: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = pid_bh // W
    h = pid_bh % W

    base = b * (W * W) + h * W + pid_w
    offs = tl.arange(0, BLOCK_H)
    mask = offs < W
    ptr = base + offs * W

    x = tl.load(X + ptr, mask=mask, other=float("-inf"))
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, 0)
    sm = e / s
    y = tl.exp(sm)

    tl.store(Y + ptr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(W)
        _softmax_exp_kernel[(B * W, W)](x, y, W, BLOCK_H=BLOCK_H)
        return y
