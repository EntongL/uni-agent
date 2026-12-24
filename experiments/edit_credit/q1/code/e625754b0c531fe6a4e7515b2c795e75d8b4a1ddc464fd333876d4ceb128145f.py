import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(x_ptr, out_ptr,
                         H, W, C,
                         shift,
                         kH, kW):
    pid = tl.program_id(0)
    n_w = W - kW + 1
    n_h = H - kH + 1
    ow = pid % n_w
    tmp = pid // n_w
    oh = tmp % n_h
    b = tmp // n_h

    col_base = oh * n_w + ow
    for c in tl.range(C):
        for kh in tl.range(kH):
            for kw in tl.range(kW):
                src_h = (oh + kh - shift) % H
                if src_h < 0:
                    src_h = src_h + H
                src_w = (ow + kw - shift) % W
                if src_w < 0:
                    src_w = src_w + W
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
            num_warps=1,
        )
        return out
