import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pixel_shuffle_kernel(x_ptr, out_ptr, batch, channels, height, width, upscale,
                               BLOCK: tl.constexpr):
    # Each program handles one (batch, height, width) pixel.
    # channels = upscale * upscale * base_channels
    # For each output channel group, we read from input channel and write to
    # the appropriate spatial location.
    pid = tl.program_id(0)
    # pid encodes (batch * height * width + h * width + w)
    w = pid % width
    h = (pid // width) % height
    b = pid // (width * height)

    base_channels = channels // (upscale * upscale)

    # For each base channel, read upscale*upscale input channels and write
    # to the output spatial locations.
    for bc in range(base_channels):
        for i in range(upscale):
            for j in range(upscale):
                # input channel index: bc * upscale^2 + i * upscale + j
                in_ch = bc * upscale * upscale + i * upscale + j
                # input value at (b, in_ch, h, w)
                val = tl.load(x_ptr + (b * channels + in_ch) * height * width + h * width + w)
                val = tl.maximum(val, 0.0)
                # output location: (b, bc, h * upscale + i, w * upscale + j)
                out_h = h * upscale + i
                out_w = w * upscale + j
                out_ch = bc
                out_idx = (b * base_channels + out_ch) * (height * upscale) * (width * upscale) \
                          + out_h * (width * upscale) + out_w
                tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        upscale = self.upscale_factor
        base_channels = channels // (upscale * upscale)
        out = torch.empty((batch, base_channels, height * upscale, width * upscale),
                          device=x.device, dtype=x.dtype)
        grid = (batch * height * width,)
        _relu_pixel_shuffle_kernel[grid](
            x, out, batch, channels, height, width, upscale,
            BLOCK=1,
        )
        return out
