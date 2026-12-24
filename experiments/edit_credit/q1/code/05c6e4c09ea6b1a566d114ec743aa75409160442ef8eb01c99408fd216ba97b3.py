import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_min_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    upscale,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    hw = height * width
    b = pid // hw
    rem = pid % hw
    h = rem // width
    w = rem % width

    r2 = upscale * upscale
    total_in_channels = channels * r2
    out_h = height * upscale
    out_w = width * width  # placeholder, will fix

    # For each (i, j) in [0, upscale)^2, compute min over channels
    for i in range(upscale):
        for j in range(upscale):
            offset = i * upscale + j
            # min over c of x[b, c*r2 + offset, h, w]
            # Load in blocks of BLOCK_C channels
            c_offsets = tl.arange(0, BLOCK_C)
            # mask for valid channels
            mask = c_offsets < channels
            # input channel index: c * r2 + offset
            in_ch = c_offsets * r2 + offset
            # pointer: x[b, in_ch, h, w]
            ptrs = x_ptr + (b * total_in_channels + in_ch) * height * width + h * width + w
            vals = tl.load(ptrs, mask=mask, other=float('inf'))
            val = tl.min(vals)
            out_oh = h * upscale + i
            out_ow = w * upscale + j
            tl.store(out_ptr + b * (out_h * out_w) + out_oh * out_w + out_ow, val)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        batch, in_channels, height, width = x.shape
        upscale = self.upscale_factor
        channels = in_channels // (upscale * upscale)
        out_h = height * upscale
        out_w = width * upscale
        out = torch.empty((batch, out_h, out_w), dtype=x.dtype, device=x.device)

        grid = (batch * height * width,)
        _pixel_shuffle_min_kernel[grid](
            x, out,
            batch, channels, height, width,
            upscale,
            BLOCK_C=128,
            num_warps=4,
        )
        return out
