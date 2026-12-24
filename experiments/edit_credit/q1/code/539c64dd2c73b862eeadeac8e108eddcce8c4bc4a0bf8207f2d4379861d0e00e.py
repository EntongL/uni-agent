import torch
import torch.nn as nn
import triton
import triton.language as tl

from reference import (
    shift_amount,
    batch_size,
    input_channels,
    height,
    width,
    kernel_size,
)


@triton.jit
def _roll_unfold_kernel(
    X, Out,
    C, H, W,
    shift_h, shift_w,
    kh, kw,
    KHW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid * BLOCK

    b = n // (C * H * W)
    t = n % (C * H * W)
    c = t // (H * W)
    t2 = t % (H * W)
    h = t2 // W
    w = t2 % W

    base = (b * C + c) * (H * W)

    for k in range(KHW):
        r = k // kw
        s = k % kw
        src_h = (h + shift_h - r) % H
        src_w = (w + shift_w - s) % W
        val = tl.load(X + base + src_h * W + src_w)
        tl.store(Out + n * KHW + k, val)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kh = kernel_size[0]
        self.kw = kernel_size[1]
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        KHW = kh * kw
        out = torch.empty((B, C * KHW, H * W), dtype=x.dtype, device=x.device)
        N = B * C * H * W
        BLOCK = 32
        grid = (triton.cdiv(N, BLOCK),)
        _roll_unfold_kernel[grid](
            x, out,
            C, H, W,
            self.shift_amount, self.shift_amount,
            kh, kw,
            KHW,
            BLOCK=BLOCK,
        )
        return out


def get_inputs():
    return [torch.randn(batch_size, input_channels, height, width)]


def get_init_inputs():
    return [shift_amount, batch_size, input_channels, kernel_size, height, width]
