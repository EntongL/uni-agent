import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_min_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    upscale,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # grid over (batch * height * width)
    hw = height * width
    b = pid // hw
    rem = pid % hw
    h = rem // width
    w = rem % width

    # output spatial size
    out_h = height * upscale
    out_w = width * upscale

    # For each output pixel (oh, ow), the source channel is:
    #   c = (oh % upscale) * upscale + (ow % upscale)
    # and source position is (oh // upscale, ow // upscale) = (h, w)
    # We need min over all channels of x[b, c, h, w] for the given (oh, ow).
    #
    # Actually pixel_shuffle: input (B, C*r^2, H, W) -> output (B, C, H*r, W*r)
    # output[b, c, h*r + i, w*r + j] = input[b, c*r*r + i*r + j, h, w]
    #
    # So for output pixel (oh, ow):
    #   h = oh // r, w = ow // r
    #   i = oh % r, j = ow % r
    #   output[b, c, oh, ow] = input[b, c*r*r + i*r + j, h, w]
    #
    # We want min over c (channels) of output[b, c, oh, ow]
    # = min over c of input[b, c*r*r + i*r + j, h, w]
    #
    # For a fixed (h, w, i, j), we min over c of input[b, c*r*r + i*r + j, h, w]
    # The channels c range 0..C-1, and the input channel index is c*r*r + i*r + j
    # which steps by r*r for each c.

    r2 = upscale * upscale
    i = (h * upscale) % upscale  # = 0 always since h*upscale % upscale == 0
    # Wait, that's wrong. Let me reconsider.
    #
    # Actually for a given output position (oh, ow):
    #   h = oh // upscale, w = ow // upscale
    #   i = oh % upscale, j = ow % upscale
    #
    # But we're iterating over (h, w) which is the INPUT spatial position.
    # For a fixed input position (h, w), the output positions are:
    #   (h*upscale + i, w*upscale + j) for i in [0, upscale), j in [0, upscale)
    #
    # For each such output position, the value from channel c is:
    #   input[b, c*r*r + i*upscale + j, h, w]
    #
    # And we want min over c of that value.
    #
    # So for each (i, j) pair, we compute:
    #   min_c input[b, c*r*r + i*upscale + j, h, w]
    # and store at output[b, h*upscale + i, w*upscale + j]

    # Load the input values for this (b, h, w) across all channels
    # Input shape: (batch, channels * r*r, height, width)
    # For fixed (b, h, w), we need input[b, :, h, w] which is a vector of size channels*r*r
    # We want elements at indices c*r*r + i*upscale + j for c in 0..channels-1

    total_in_channels = channels * r2
    # Load all input channels for this (b, h, w)
    # Use a loop over channels in blocks
    acc = tl.full([1], float('inf'), dtype=tl.float32)

    for i in range(upscale):
        for j in range(upscale):
            offset = i * upscale + j
            # min over c of x[b, c*r2 + offset, h, w]
            val = tl.full([1], float('inf'), dtype=tl.float32)
            for c in range(channels):
                idx = c * r2 + offset
                v = tl.load(x_ptr + (b * total_in_channels + idx) * height * width + h * width + w)
                val = tl.minimum(val, v)
            # store to output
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
            BLOCK_H=1,
            BLOCK_W=1,
            num_warps=1,
        )
        return out
