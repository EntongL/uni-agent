import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(x_ptr, out_ptr,
                         H, W, C,
                         shift,
                         kH, kW,
                         BLOCK_H: tl.constexpr,
                         BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    n_w = W - kW + 1
    n_h = H - kH + 1
    # grid over (batch*channel) * output_h * output_w
    # We index output pixels; each program handles one output pixel block.
    # Simpler: one program per (b, oh, ow) handling all channels and taps.
    # Layout: pid -> (b, oh, ow)
    ow = pid % n_w
    tmp = pid // n_w
    oh = tmp % n_h
    b = tmp // n_h

    # For each channel c and each tap (kh, kw), compute value
    # out shape from F.unfold: (batch, C*kH*kW, L) where L = n_h * n_w
    # column index in out = (c * kH + kh) * n_w + ... actually unfold layout:
    # out[b, (c * kH + kh) * kW + kw, oh * n_w + ow]
    # Let's verify: F.unfold gives columns of size C*kH*kW, length L
    # The column index ordering: for each c, for each kh, for each kw
    col_base = oh * n_w + ow
    for c in tl.range(C):
        for kh in tl.range(kH):
            for kw in tl.range(kW):
                src_h = (oh + kh + shift) % H
                src_w = (ow + kw + shift) % W
                val = tl.load(x_ptr + b * C * H * W + c * H * W + src_h * W + src_w)
                col = (c * kH + kh) * kW + kw
                tl.store(out_ptr + b * (C * kH * kW) * (n_h * n_w) + col * (n_h * n_w) + col_base, val)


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
        x = x.contiguous()
        H, W, C = self.height, self.width, self.input_channels
        kH, kW = self.kernel_size
        n_h = H - kH + 1
        n_w = W - kW + 1
        L = n_h * n_w
        out = torch.empty((self.batch_size, C * kH * kW, L), device=x.device, dtype=x.dtype)
        grid = (self.batch_size * n_h * n_w,)
        _roll_unfold_kernel[grid](
            x, out, H, W, C, self.shift_amount, kH, kW,
            BLOCK_H=1, BLOCK_W=1,
            num_warps=1,
        )
        return out
