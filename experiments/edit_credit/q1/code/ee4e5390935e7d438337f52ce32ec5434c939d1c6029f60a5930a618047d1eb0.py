import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(x_ptr, out_ptr,
                        C, H, W, kh, kw,
                        sh, sw,
                        KHW: tl.constexpr,
                        BLOCK_H: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    pw = tl.program_id(2)

    offs_h = tl.arange(0, BLOCK_H)
    hmask = offs_h < H

    # rolled (circular) base coordinates
    rh = (offs_h + sh) % H
    rw = (pw + sw) % W

    # output channel-block base (channel-major: c*KHW)
    o_base = out_ptr + n * (C * KHW * H * W) + c * (KHW * H * W)
    x_base = x_ptr + (n * C + c) * H * W

    # loop over the kh*kw window, row-major (kh major, kw minor)
    for i in tl.static_range(KHW):
        kh_idx = i // kw
        kw_idx = i % kw
        src_h = (rh + kh_idx) % H
        src_w = (rw + kw_idx) % W
        val = tl.load(x_base + src_h * W + src_w, mask=hmask, other=0.0)
        dst = o_base + i * (H * W) + offs_h * W + pw
        tl.store(dst, val, mask=hmask)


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

        out = torch.empty((N, C * KHW, H * W), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        grid = (N, C, W)
        _roll_unfold_kernel[grid](
            x, out, C, H, W, kh, kw, sh, sw,
            KHW=KHW,
            BLOCK_H=BLOCK_H,
        )
        return out
