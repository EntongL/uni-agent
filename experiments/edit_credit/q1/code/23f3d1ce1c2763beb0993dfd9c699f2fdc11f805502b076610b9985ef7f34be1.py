import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    channels, height, width,
    shift, kh, kw,
):
    pid = tl.program_id(0)
    out_h = height - kh + 1
    out_w = width - kw + 1
    b = pid // (out_h * out_w)
    rem = pid % (out_h * out_w)
    oh = rem // out_w
    ow = rem % out_w

    for c in range(channels):
        for ih in range(kh):
            for iw in range(kw):
                src_h = oh + ih - shift
                src_w = ow + iw - shift
                # wrap around
                src_h = tl.where(src_h < 0, src_h + height, src_h)
                src_w = tl.where(src_w < 0, src_w + width, src_w)
                val = tl.load(x_ptr + ((b * channels + c) * height + src_h) * width + src_w)
                col_idx = c * (kh * kw) + ih * kw + iw
                row_idx = oh * out_w + ow
                tl.store(out_ptr + (b * (channels * kh * kw) + col_idx) * (out_h * out_w) + row_idx, val)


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
        kh, kw = self.kernel_size
        out_h = self.height - kh + 1
        out_w = self.width - kw + 1
        out = torch.empty(
            (self.batch_size, self.input_channels * kh * kw, out_h * out_w),
            device=x.device, dtype=x.dtype,
        )
        grid = (self.batch_size * out_h * out_w,)
        _roll_unfold_kernel[grid](
            x, out,
            self.input_channels, self.height, self.width,
            self.shift_amount, kh, kw,
        )
        return out
