import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    B, C, H, W, KS,
    shift_h, shift_w,
    BLOCK_W: tl.constexpr,
):
    # one program per (b, c, h) -> writes the H x W block for that output row h
    pid = tl.program_id(0)
    b = pid // (C * H)
    rem = pid % (C * H)
    c = rem // H
    h = rem % H

    base = b * C * H * W + c * H * W
    out_base = b * (C * KS * KS) * H * W + c * (KS * KS) * H * W + h * W

    # W is a power of two, so a column shift is a pure rotate:
    #   (w + ckw - 1 - shift_w) mod W == ((w - shift_w) mod W) + (ckw - 1)
    # Build one contiguous 1-D gather of length 3*BLOCK_W that covers all 3
    # kernel columns for every w, then fold ckw with a masked sum.
    w = tl.arange(0, BLOCK_W)
    base_col = (w - shift_w) % W
    i = tl.arange(0, 3 * BLOCK_W)
    ckw = i % 3
    col2d = base_col[i // 3] + (ckw - 1)
    gmask = (w[i // 3] < W) & (ckw < 3)

    # ckh = 0 -> input row (h - shift_h) mod H
    r0 = base + ((h - shift_h) % H) * W
    tl.store(out_base + (0 * 3) * H * W + w,
             tl.sum(tl.load(r0 + col2d, mask=gmask, other=0.0) * tl.where(ckw == 0, 1.0, 0.0), axis=0),
             mask=w < W)
    # ckh = 1 -> input row (h + 1 - shift_h) mod H
    r1 = base + ((h + 1 - shift_h) % H) * W
    tl.store(out_base + (1 * 3) * H * W + w,
             tl.sum(tl.load(r1 + col2d, mask=gmask, other=0.0) * tl.where(ckw == 1, 1.0, 0.0), axis=0),
             mask=w < W)
    # ckh = 2 -> input row (h + 2 - shift_h) mod H
    r2 = base + ((h + 2 - shift_h) % H) * W
    tl.store(out_base + (2 * 3) * H * W + w,
             tl.sum(tl.load(r2 + col2d, mask=gmask, other=0.0) * tl.where(ckw == 2, 1.0, 0.0), axis=0),
             mask=w < W)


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
        B, C, H, W = x.shape
        kH, kW = self.kernel_size
        out = torch.empty((B, C * kH * kW, H * W), dtype=x.dtype, device=x.device)
        BLOCK_W = max(triton.next_power_of_2(W), 16)
        grid = (B * C * H,)
        _roll_unfold_kernel[grid](
            x, out, B, C, H, W, kW,
            self.shift_amount, self.shift_amount,
            BLOCK_W=BLOCK_W,
        )
        return out
