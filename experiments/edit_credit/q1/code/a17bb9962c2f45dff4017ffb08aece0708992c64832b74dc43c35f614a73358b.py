import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pixel_shuffle_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    upscale,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, height, width) output pixel block.
    # Input:  [batch, channels, height, width]
    # Output: [batch, channels // upscale^2, height*upscale, width*upscale]
    # channels = (upscale^2) * (channels // upscale^2)
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    c_groups = channels // (upscale * upscale)
    # For each output channel group g and each (r, c) in upscale x upscale:
    #   in_channel = g * upscale^2 + r * upscale + c
    #   out[ b, g, h*upscale + r, w*upscale + c ] = relu( x[ b, in_channel, h, w ] )
    for g in range(c_groups):
        for r in range(upscale):
            for c in range(upscale):
                in_ch = g * upscale * upscale + r * upscale + c
                val = tl.load(x_ptr + (b * channels + in_ch) * height * width + h * width + w)
                val = tl.maximum(val, 0.0)
                out_h = h * upscale + r
                out_w = w * upscale + c
                out_ch = g
                out_hsize = height * upscale
                out_wsize = width * upscale
                out_idx = ((b * c_groups + out_ch) * out_hsize + out_h) * out_wsize + out_w
                tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        upscale = self.upscale_factor
        out_channels = channels // (upscale * upscale)
        out = torch.empty(
            (batch, out_channels, height * upscale, width * upscale),
            dtype=x.dtype, device=x.device,
        )
        grid = (batch, height, width)
        _relu_pixel_shuffle_kernel[grid](
            x, out,
            batch, channels, height, width,
            upscale,
            BLOCK=1,
        )
        return out
