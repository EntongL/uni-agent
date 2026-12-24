import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(X, W, B, Y,
                   H, Wd,
                   C,
                   HP, WP,
                   top, bottom, left, right,
                   eps,
                   BL: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)

    # per (b, c) channel vector over spatial pad dims
    offs = tl.arange(0, BL)
    hp = offs // WP
    wp = offs % WP
    inH = hp - top
    inW = wp - left
    inside = (hp >= 0) & (hp < H) & (wp >= 0) & (wp < Wd) & (inH >= 0) & (inH < H) & (inW >= 0) & (inW < Wd)

    src = b * (C * H * Wd) + c * (H * Wd) + inH * Wd + inW
    xv = tl.load(X + src, mask=inside, other=0.0)

    n = H * Wd
    m = tl.sum(xv, 0) / n
    xc = xv - m
    var = tl.sum(xc * xc, 0) / n
    rstd = tl.rsqrt(var + eps)

    y = xc * rstd

    wc = tl.load(W + c, mask=(c < C), other=0.0)
    bc = tl.load(B + c, mask=(c < C), other=0.0)
    yv = y * wc + bc

    yptr = b * (C * HP * WP) + c * (HP * WP) + hp * WP + wp
    tl.store(Y + yptr, yv, mask=inside)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.register_buffer("weight", torch.ones(num_channels, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(num_channels, dtype=torch.float32))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        Bsz, C, H, Wd = x.shape
        # Ascend NPU ZeroPad2d convention: (top, bottom, left, right) ->
        # top=padding[1], bottom=padding[3], left=padding[0], right=padding[2]
        p0, p1, p2, p3 = self.padding
        top = p1
        bottom = p3
        left = p0
        right = p2
        HP = H + top + bottom
        WP = Wd + left + right
        xdev = x.device

        y = torch.empty((Bsz, C, HP, WP), device=xdev, dtype=x.dtype)

        BL = triton.next_power_of_2(HP * WP)

        def grid(meta):
            return (Bsz, C)

        _pad_ln_kernel[grid](
            x, self.weight, self.bias, y,
            H, Wd, C, HP, WP,
            top, bottom, left, right,
            self.eps,
            BL,
        )
        return y
