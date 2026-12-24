import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Y, HW, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)

    offs_w = tl.arange(0, BLOCK_W)
    offs_h = tl.arange(0, BLOCK_H)

    base = X + row * HW
    ptrs = base + offs_h[:, None] * W + offs_w[None, :]
    mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)
    x = tl.load(ptrs, mask=mask, other=-float("inf"))

    # softmax along dim=1 (the W axis) for each of the H rows in this row-tile
    row_max = tl.max(x, axis=1)  # (BLOCK_H,)
    x_shift = x - row_max[:, None]
    e = tl.exp(x_shift)
    denom = tl.sum(e, axis=1)  # (BLOCK_H,)
    sm = e / denom[:, None]
    out = tl.exp(sm)
    tl.store(Y + row * HW + offs_h[:, None] * W + offs_w[None, :], out, mask=mask)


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
        BLOCK_W = _next_pow2(Wd)
        _softmax_exp_kernel[(B,)](x, y, H * Wd, H, Wd, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return y
