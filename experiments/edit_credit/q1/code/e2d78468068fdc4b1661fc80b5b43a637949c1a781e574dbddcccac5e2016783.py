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
    BC: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // L
    l = pid % L
    y = l // W
    x = l % W

    # circular roll: out(y, x) = x[(y - shift) % H, (x - shift) % W]
    yy = (y - shift) % H
    xx = (x - shift) % W

    out_base = out_ptr + b * (C * KH * KW * L) + l
    x_base = x_ptr + (b * C) * (H * W) + yy * W + xx

    c = tl.arange(0, BC)
    kh = tl.arange(0, BK)
    kw = tl.arange(0, BK)
    c = c[:, None, None]
    kh = kh[None, :, None]
    kw = kw[None, None, :]

    cmask = c < C
    kmask = (kh < KH) & (kw < KW)

    offs = c * (H * W) + kh * W + kw
    vals = tl.load(x_base + offs, mask=(cmask & kmask), other=0.0)
    tl.store(out_base + (c * KH + kh) * KW + kw, vals, mask=(cmask & kmask))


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
        BK = triton.next_power_of_2(max(KH, KW))

        def grid(meta):
            return (B * L,)

        _roll_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            shift, KH, KW, L,
            BC=BC, BK=BK,
        )
        return out
