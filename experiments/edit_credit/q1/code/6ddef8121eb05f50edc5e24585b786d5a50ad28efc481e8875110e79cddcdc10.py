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
    BLOCK: tl.constexpr,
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
    x_base = x_ptr + (b * C + 0) * (H * W) + yy * W + xx

    c = tl.arange(0, C)
    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)
    c = c[:, None, None]
    kh = kh[None, :, None]
    kw = kw[None, None, :]

    vals = tl.load(x_base + c * (H * W) + kh * W + kw)
    tl.store(out_base + (c * KH + kh) * KW + kw, vals)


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

        def grid(meta):
            return (B * L,)

        _roll_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            shift, KH, KW, L,
            BLOCK=1,
        )
        return out
