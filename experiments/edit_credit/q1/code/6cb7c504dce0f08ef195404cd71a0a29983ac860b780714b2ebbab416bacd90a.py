import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(x_ptr, out_ptr,
                        C, H, W, SH, SW, kh, kw,
                        sh, sw,
                        KHW: tl.constexpr,
                        BLOCK_H: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    p1 = tl.program_id(2)

    offs_0 = tl.arange(0, BLOCK_H)
    m0 = offs_0 < SH

    # rolled (circular) top-left base coordinates for each spatial position
    r0 = (offs_0 + sh) % H
    r1 = (p1 + sw) % W

    # output channel-block base (channel-major: c*KHW)
    o_base = out_ptr + n * (C * KHW * SH * SW) + c * (KHW * SH * SW)
    x_base = x_ptr + (n * C + c) * H * W

    # loop over the kh*kw window, row-major (kh major, kw minor)
    for i in tl.static_range(KHW):
        kh_idx = i // kw
        kw_idx = i % kw
        src0 = (r0 + kh_idx) % H
        src1 = (r1 + kw_idx) % W
        val = tl.load(x_base + src0 * W + src1, mask=m0, other=0.0)
        dst = o_base + i * (SH * SW) + offs_0 * SW + p1
        tl.store(dst, val, mask=m0)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.kernel_size
        sh = self.shift_amount
        sw = self.shift_amount
        KHW = kh * kw
        SH = H - kh + 1
        SW = W - kw + 1

        out = torch.empty((N, C * KHW, SH * SW), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        grid = (N, C, SW)
        _roll_unfold_kernel[grid](
            x, out, C, H, W, SH, SW, kh, kw, sh, sw,
            KHW=KHW,
            BLOCK_H=BLOCK_H,
        )
        return out
