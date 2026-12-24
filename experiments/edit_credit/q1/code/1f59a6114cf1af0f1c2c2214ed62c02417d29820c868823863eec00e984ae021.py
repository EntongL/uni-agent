import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_sum_kernel(x_ptr, out_ptr,
                               batch_size, in_channels, height, width,
                               upscale_factor,
                               BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles one (batch, out_h, out_w) output pixel.
    # out shape: (batch, 1, height*upscale, width*upscale)
    # For output pixel (oh, ow), the source channel is:
    #   c = (oh % upscale_factor) * (width * upscale_factor) + (ow % upscale_factor)
    # and the source spatial location is (oh // upscale_factor, ow // upscale_factor)
    # The sum is over all in_channels, so we sum x[b, c, sh, sw] for all c.
    #
    # Actually, PixelShuffle: input (N, C*r^2, H, W) -> output (N, C, H*r, W*r)
    # output[n, c, h*r+i, w*r+j] = input[n, c*r^2 + i*r + j, h, w]
    #
    # So for output pixel (oh, ow):
    #   h = oh // r, w = ow // r, i = oh % r, j = ow % r
    #   output[n, c, oh, ow] = input[n, c*r^2 + i*r + j, h, w]
    #
    # We sum over dim=1 (the C dimension of output), so:
    #   result[n, 0, oh, ow] = sum_c input[n, c*r^2 + i*r + j, h, w]
    #
    # This means for a fixed (oh, ow), we sum over c from 0 to C-1:
    #   sum of input[n, c*r^2 + i*r + j, h, w] for c in [0, C)
    #
    # The indices c*r^2 + i*r + j for c in [0, C) with fixed i, j are:
    #   i*r + j, r^2 + i*r + j, 2*r^2 + i*r + j, ...
    # i.e., starting at i*r+j with step r^2.

    n = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)

    r = upscale_factor
    h = oh // r
    w = ow // r
    i = oh % r
    j = ow % r

    # Sum over c: input[n, c*r^2 + i*r + j, h, w]
    # Total channels in input = in_channels = C * r^2
    # So c ranges from 0 to C-1 where C = in_channels // (r*r)
    num_c = in_channels // (r * r)

    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for c in range(num_c):
        channel_idx = c * r * r + i * r + j
        val = tl.load(x_ptr + n * in_channels * height * width
                       + channel_idx * height * width
                       + h * width + w)
        total += val

    out_idx = n * (height * r) * (width * r) + oh * (width * r) + ow
    tl.store(out_ptr + out_idx, total)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        r = self.upscale_factor
        out_h = height * r
        out_w = width * r
        out = torch.empty((batch_size, 1, out_h, out_w), device=x.device, dtype=x.dtype)

        grid = (batch_size, out_h, out_w)
        _pixel_shuffle_sum_kernel[grid](
            x, out,
            batch_size, in_channels, height, width,
            r,
            BLOCK_H=1, BLOCK_W=1,
        )
        return out
