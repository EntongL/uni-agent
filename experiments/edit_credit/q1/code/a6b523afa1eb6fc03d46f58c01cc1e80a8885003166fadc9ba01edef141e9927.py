import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, H, W, BLOCK_H: tl.constexpr):
    r = tl.program_id(0)
    w = tl.program_id(1)
    h = tl.arange(0, BLOCK_H)
    mask = h < H
    base = r * H * W + h[:, None] * W + w
    x = tl.load(X + base, mask=mask[:, None], other=float("-inf"))
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, 0)
    p = e / s
    y = p / (1.0 + p)
    tl.store(Y + base, y, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R, H, W = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        _softmax_sigmoid_kernel[(R, W)](x, y, H, W, BLOCK_H=BLOCK_H)
        return y
