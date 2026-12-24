import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    shift, kh, kw,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one output position (oh, ow)
    out_h = height - kh + 1
    out_w = width - kw + 1
    oh = pid // out_w
    ow = pid % out_w

    # output index: [batch, out_h * out_w, channels * kh * kw]
    # unfold layout: for each (b, oh, ow), the columns are ordered
    # c (channel), then kh, then kw  -> index = (c * kh + ih) * kw + iw
    # Actually F.unfold layout: [batch, channels*kh*kw, L] where L = out_h*out_w
    # The column index within the patch: c * (kh*kw) + ih * kw + iw
    # Output tensor shape: [batch, channels*kh*kw, out_h*out_w]
    # So out[b, c*kh*kw + ih*kw + iw, oh*out_w + ow] = rolled_x[b, c, oh+ih, ow+iw]

    for c in range(channels):
        for ih in range(kh):
            for iw in range(kw):
                # rolled coordinate: (oh + ih - shift) mod height, (ow + iw - shift) mod width
                src_h = (oh + ih - shift) % height
                src_w = (ow + iw - shift) % width
                val = tl.load(x_ptr + ((c * height + src_h) * width + src_w) * 1 + 0)
                # x is [batch, channels, height, width], but we only handle batch=0 here
                # Need to handle all batches. Let's restructure.
                pass

    # Simpler: handle one (b, oh, ow) per program, loop over channels*kh*kw
    # x layout: [batch, channels, height, width]
    # x[b, c, h, w] is at offset ((b * channels + c) * height + h) * width + w
    b = pid // (out_h * out_w)
    rem = pid % (out_h * out_w)
    oh = rem // out_w
    ow = rem % out_w

    for c in range(channels):
        for ih in range(kh):
            for iw in range(kw):
                src_h = (oh + ih - shift) % height
                src_w = (ow + iw - shift) % width
                val = tl.load(x_ptr + ((b * channels + c) * height + src_h) * width + src_w)
                col_idx = c * (kh * kw) + ih * kw + iw
                row_idx = oh * out_w + ow
                # out is [batch, channels*kh*kw, out_h*out_w]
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
            self.batch_size, self.input_channels, self.height, self.width,
            self.shift_amount, kh, kw,
            BLOCK_H=1, BLOCK_W=1,
        )
        return out
