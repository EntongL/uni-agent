import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_mul_kernel(
    x_ptr, out_ptr,
    batch, channels, in_h, in_w,
    pad_left, pad_top,
    mul_factor,
):
    # single program handles the entire small tensor
    out_h = in_h + 2 * pad_top
    out_w = in_w + 2 * pad_left
    for b in range(batch):
        for c in range(channels):
            for oy in range(out_h):
                for ox in range(out_w):
                    ix = ox - pad_left
                    iy = oy - pad_top
                    if (ix >= 0) & (ix < in_w) & (iy >= 0) & (iy < in_h):
                        val = tl.load(x_ptr + ((b * channels + c) * in_h + iy) * in_w + ix)
                        val = val * mul_factor
                    else:
                        val = 0.0
                    tl.store(out_ptr + ((b * channels + c) * out_h + oy) * out_w + ox, val)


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
        _pad_mul_kernel[(1,)](
            x, out,
            batch, channels, in_h, in_w,
            pad_left, pad_top,
            self.mul_factor,
        )
        return out
