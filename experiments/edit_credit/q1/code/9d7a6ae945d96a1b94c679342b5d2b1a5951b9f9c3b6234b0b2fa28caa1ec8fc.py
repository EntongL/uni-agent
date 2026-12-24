import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sigmoid_kernel(
    x_ptr, out_ptr,
    batch, in_channels, height, width,
    pad_left, pad_right, pad_top, pad_bottom,
    BLOCK: tl.constexpr,
):
    # Output spatial dims
    out_h = height + pad_top + pad_bottom
    out_w = width + pad_left + pad_right
    out_c = in_channels  # channels unchanged by pad

    pid = tl.program_id(0)
    # Each program handles one (batch, channel) plane, looping over output rows/cols
    plane = pid
    b = plane // out_c
    c = plane % out_c

    for oh in range(0, out_h):
        for ow in range(0, out_w, BLOCK):
            ow_off = ow + tl.arange(0, BLOCK)
            ow_mask = ow_off < out_w
            # map to input coords
            ih = oh - pad_top
            iw = ow_off - pad_left
            valid = (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width) & ow_mask
            idx = ((b * in_channels + c) * height + ih) * width + iw
            val = tl.load(x_ptr + idx, mask=valid, other=0.0)
            y = tl.sigmoid(val)
            oidx = ((b * out_c + c) * out_h + oh) * out_w + ow_off
            tl.store(out_ptr + oidx, y, mask=ow_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, pad_size):
        super().__init__()
        self.pad = pad_size
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        pad_left, pad_right, pad_top, pad_bottom = self.pad
        batch, in_channels, height, width = x.shape
        out_c = in_channels
        out_h = height + pad_top + pad_bottom
        out_w = width + pad_left + pad_right
        out = torch.empty((batch, out_c, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (batch * out_c,)
        _pad_sigmoid_kernel[grid](
            x, out,
            batch, in_channels, height, width,
            pad_left, pad_right, pad_top, pad_bottom,
            BLOCK=32,
        )
        return out
