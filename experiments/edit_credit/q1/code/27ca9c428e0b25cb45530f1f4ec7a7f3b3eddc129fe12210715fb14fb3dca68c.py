import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr,
    out_ptr,
    B,
    C,
    H,
    W,
    shift,
    KH,
    KW,
    L,
    BL,
    BC: tl.constexpr,
):
    start = tl.program_id(0) * BL
    end = tl.minimum(start + BL, B * L)

    c = tl.arange(0, BC)
    cmask = c < C

    for pid in tl.range(start, end, num_stages=1):
        b = pid // L
        l = pid % L
        y = l // W
        x = l % W

        base_out = out_ptr + b * (C * KH * KW * L) + l
        base_x = x_ptr + (b * C) * (H * W)

        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                # spatial-pooling offsets in {-1,0,1}
                oy = (kh - (KH - 1) // 2)
                ox = (kw - (KW - 1) // 2)
                sy = (y + oy - shift) % H
                sx = (x + ox - shift) % W
                vals = tl.load(base_x + c * (H * W) + sy * W + sx, mask=cmask, other=0.0)
                tl.store(base_out + (c * KH + kh) * KW + kw, vals, mask=cmask)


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
        shift = self.shift_amount
        KH, KW = self.kernel_size
        L = H * W

        out = torch.empty((B, C * KH * KW, L), device=x.device, dtype=x.dtype)

        BC = triton.next_power_of_2(C)
        total = B * L
        BL = (total + 255) // 256
        BL = max(BL, 1)

        def grid(meta):
            return (256,)

        _roll_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            shift, KH, KW, L,
            BL,
            BC=BC,
        )
        return out
