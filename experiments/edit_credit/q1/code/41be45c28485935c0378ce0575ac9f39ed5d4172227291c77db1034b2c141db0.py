import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Out,
                            B, H, W,
                            BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // W
    w = pid % W

    base = X + (b * H + w)
    offs_h = tl.arange(0, BLOCK_H)
    hmask = offs_h < H
    x = tl.load(base + offs_h * W, mask=hmask, other=float("-inf"))

    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    s = tl.sum(e, axis=0)
    sm = e / s
    y = tl.sigmoid(sm)
    tl.store(Out + (b * H + w) + offs_h * W, y, mask=hmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_H = max(triton.next_power_of_2(H), 1)
        _softmax_sigmoid_kernel[(B * W,)](
            x, out, B, H, W, BLOCK_H=BLOCK_H)
        return out
