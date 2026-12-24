import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_zeropad_kernel(
    x_ptr, out_ptr,
    batch, in_channels, height, width,
    pad,
    BLOCK: tl.constexpr,
):
    # out shape: (batch, in_channels, height + 2*pad, width + 2*pad)
    out_h = height + 2 * pad
    out_w = width + 2 * pad
    out_inner = out_h * out_w

    pid = tl.program_id(0)
    # each program handles one (batch, channel) plane
    plane = pid
    b = plane // in_channels
    c = plane % in_channels

    # output plane offset
    out_base = out_ptr + plane * out_inner

    # iterate over output rows
    for oh in range(0, out_h):
        ih = oh - pad
        in_row_valid = (ih >= 0) & (ih < height)
        for ow in range(0, out_w, BLOCK):
            ow_off = tl.arange(0, BLOCK)
            iw = ow + ow_off - pad
            in_col_valid = (iw >= 0) & (iw < width)
            valid = in_row_valid & in_col_valid
            # load input
            in_idx = (b * in_channels + c) * height * width + ih * width + iw
            x = tl.load(x_ptr + in_idx, mask=valid, other=0.0)
            # silu
            y = x * tl.sigmoid(x)
            tl.store(out_base + oh * out_w + ow + ow_off, y,
                     mask=ow_off < out_w)


class ModelNew(nn.Module):
    def __init__(self, padding):
        super().__init__()
        self.padding = padding

    def forward(self, x):
        batch, in_channels, height, width = x.shape
        pad = self.padding
        out_h = height + 2 * pad
        out_w = width + 2 * pad
        out = torch.empty((batch, in_channels, out_h, out_w),
                          dtype=x.dtype, device=x.device)
        grid = (batch * in_channels,)
        _silu_zeropad_kernel[grid](
            x, out,
            batch, in_channels, height, width,
            pad,
            BLOCK=64,
        )
        return out
