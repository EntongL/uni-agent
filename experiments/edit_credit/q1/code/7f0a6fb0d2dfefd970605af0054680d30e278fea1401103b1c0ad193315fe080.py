import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Y, HW, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    w = tl.program_id(1)

    offs_h = tl.arange(0, BLOCK_H)

    base = X + b * HW + w
    ptrs = base + offs_h[:, None] * W
    mask = offs_h < H
    x = tl.load(ptrs, mask=mask[:, None], other=-float("inf"))  # (BLOCK_H, 1)

    # softmax along dim=1 (the H axis)
    row_max = tl.max(x, axis=0)  # scalar
    e = tl.exp(x - row_max)
    denom = tl.sum(e, axis=0)  # scalar
    sm = e / denom
    out = tl.exp(sm)
    tl.store(Y + b * HW + w + offs_h[:, None] * W, out, mask=mask[:, None])


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, H, Wd = x.shape
        y = torch.empty_like(x)
        BLOCK_H = _next_pow2(H)
        _softmax_exp_kernel[(B, Wd)](x, y, H * Wd, H, Wd, BLOCK_H=BLOCK_H, BLOCK_W=1)
        return y
