import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_mul_kernel(
    x_ptr, out_ptr,
    in_h, in_w,
    pad_left, pad_top,
    mul_factor,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    out_h = in_h + 2 * pad_top
    out_w = in_w + 2 * pad_left

    for oy in range(0, out_h, BLOCK_H):
        for ox in range(0, out_w, BLOCK_W):
            oy_idx = oy + tl.arange(0, BLOCK_H)
            ox_idx = ox + tl.arange(0, BLOCK_W)
            ix = ox_idx - pad_left
            iy = oy_idx - pad_top
            valid = (ix >= 0) & (ix < in_w) & (iy >= 0) & (iy < in_h)
            val = tl.load(x_ptr + (b * in_h + iy) * in_w + ix, mask=valid, other=0.0)
            val = val * mul_factor
            out_idx = (b * out_h + oy_idx) * out_w + ox_idx
            tl.store(out_ptr + out_idx, val, mask=(oy_idx < out_h) & (ox_idx < out_w))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, padding_value, mul_factor):
        super().__init__()
        self.mul_factor = mul_factor
        self.padding_value = padding_value

    def forward(self, x):
        pad_left, pad_right, pad_top, pad_bottom = self.padding_value
        batch, channels, in_h, in_w = x.shape
        out_h = in_h + pad_top + pad_bottom
        out_w = in_w + pad_left + pad_right
        out = torch.empty((batch, channels, out_h, out_w), dtype=x.dtype, device=x.device)
        grid = (batch, channels)
        _pad_mul_kernel[grid](
            x, out,
            in_h, in_w,
            pad_left, pad_top,
            self.mul_factor,
            BLOCK_H=8, BLOCK_W=8,
        )
        return out
