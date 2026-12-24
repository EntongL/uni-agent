import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x, out, batch, channels, h, w, pad_top, pad_bottom, pad_left, pad_right, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    out_h = h + pad_top + pad_bottom
    out_w = w + pad_left + pad_right

    x_base = x + (b * channels + c) * h * w
    out_base = out + (b * channels + c) * out_h * out_w

    for oy in range(0, out_h):
        iy = oy - pad_top
        in_row_valid = (iy >= 0) & (iy < h)
        for ox_blk in range(0, out_w, BLOCK):
            ox = ox_blk + tl.arange(0, BLOCK)
            ix = ox - pad_left
            in_col_valid = (ix >= 0) & (ix < w) & in_row_valid
            # use safe index to avoid negative indexing
            safe_ix = tl.where(in_col_valid, ix, 0)
            safe_iy = tl.where(in_row_valid, iy, 0)
            vals = tl.load(x_base + safe_iy * w + safe_ix, mask=in_col_valid, other=0.0)
            # manual sign: 1 if > 0, -1 if < 0, 0 if == 0
            result = tl.where(vals > 0, 1.0, tl.where(vals < 0, -1.0, 0.0))
            tl.store(out_base + oy * out_w + ox, result, mask=(ox < out_w))


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_top, pad_bottom, pad_left, pad_right = self.value
        batch, channels, h, w = x.shape
        out_h = h + pad_top + pad_bottom
        out_w = w + pad_left + pad_right
        out = torch.empty((batch, channels, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK = 256
        grid = (batch * channels,)
        _pad_sign_kernel[grid](
            x, out, batch, channels, h, w,
            pad_top, pad_bottom, pad_left, pad_right,
            BLOCK=BLOCK,
        )
        return out
