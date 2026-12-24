import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_sigmoid_flat(X, OUT,
                       B, C, H, W,
                       s1, s2,
                       CHW, HW, W2,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)

    # Decompose flat output index into (b, c, h, w)
    w = offs % W
    hw = offs // W
    h = hw % H
    ch = hw // H
    c = ch % C
    b = ch // C

    # Rolled source indices
    src_c = (c - s1) % C
    src_h = (h - s2) % H

    # Source flat index: b*(C*H*W) + src_c*(H*W) + src_h*W + w
    src_idx = b * CHW + src_c * HW + src_h * W + w

    x_vals = tl.load(X + src_idx)
    y_vals = tl.sigmoid(x_vals)
    tl.store(OUT + offs, y_vals)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        B, C, H, W = x.shape
        s1, s2 = self.shift_amount
        x = x.contiguous()
        out = torch.empty_like(x)

        total = B * C * H * W
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        CHW = C * H * W
        HW = H * W

        _roll_sigmoid_flat[grid](
            x, out,
            B, C, H, W,
            s1, s2,
            CHW, HW, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
