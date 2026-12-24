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
    # one program per (b, c, h); writes the W outputs for output row h.
    # out[b, c*9 + ckh*3 + ckw] = x[b, c, (h+ckh-shift_h) mod H, (w+ckw-shift_w) mod W]
    pid = tl.program_id(0)
    b = pid // (C * H)
    rem = pid % (C * H)
    c = rem // H
    h = rem % H

    base = b * C * H * W + c * H * W
    out_base = b * (C * KS * KS) * H * W + c * (KS * KS) * H * W + h * W

    w = tl.arange(0, BLOCK_W)
    wm = w < W

    # ckh = 0 -> input row (h - shift_h) mod H
    r0 = base + ((h - shift_h) % H) * W
    a0 = tl.load(r0 + ((w - shift_w) % W), mask=wm, other=0.0)
    b0 = tl.load(r0 + ((w + 1 - shift_w) % W), mask=wm, other=0.0)
    c0 = tl.load(r0 + ((w + 2 - shift_w) % W), mask=wm, other=0.0)
    tl.store(out_base + 0 * H * W + w, a0, mask=wm)
    tl.store(out_base + 1 * H * W + w, b0, mask=wm)
    tl.store(out_base + 2 * H * W + w, c0, mask=wm)

    # ckh = 1 -> input row (h + 1 - shift_h) mod H
    r1 = base + ((h + 1 - shift_h) % H) * W
    a1 = tl.load(r1 + ((w - shift_w) % W), mask=wm, other=0.0)
    b1 = tl.load(r1 + ((w + 1 - shift_w) % W), mask=wm, other=0.0)
    c1 = tl.load(r1 + ((w + 2 - shift_w) % W), mask=wm, other=0.0)
    tl.store(out_base + 3 * H * W + w, a1, mask=wm)
    tl.store(out_base + 4 * H * W + w, b1, mask=wm)
    tl.store(out_base + 5 * H * W + w, c1, mask=wm)

    # ckh = 2 -> input row (h + 2 - shift_h) mod H
    r2 = base + ((h + 2 - shift_h) % H) * W
    a2 = tl.load(r2 + ((w - shift_w) % W), mask=wm, other=0.0)
    b2 = tl.load(r2 + ((w + 1 - shift_w) % W), mask=wm, other=0.0)
    c2 = tl.load(r2 + ((w + 2 - shift_w) % W), mask=wm, other=0.0)
    tl.store(out_base + 6 * H * W + w, a2, mask=wm)
    tl.store(out_base + 7 * H * W + w, b2, mask=wm)
    tl.store(out_base + 8 * H * W + w, c2, mask=wm)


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
