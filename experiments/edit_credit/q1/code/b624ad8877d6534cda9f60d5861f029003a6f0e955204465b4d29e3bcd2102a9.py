import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_bucketize_kernel(
    x_ptr, out_ptr, boundaries_ptr,
    batch, in_channels, height, width,
    upscale, num_boundaries,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, out_h, out_w) pixel.
    # out spatial size = height * upscale, width * upscale
    out_h = height * upscale
    out_w = width * upscale
    total = batch * out_h * out_w

    pid = tl.program_id(0)
    # loop over pixels in strides of num_programs
    nprog = tl.num_programs(0)
    for base in range(pid, total, nprog):
        b = base // (out_h * out_w)
        rem = base % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w

        # input pixel location
        ih = oh // upscale
        iw = ow // upscale
        # channel offset within the upscale x upscale block
        # PixelShuffle: input channel c maps to (c // (upscale*upscale)) base channel
        # and position (c % upscale, c // upscale % upscale)
        # out channel = c // (upscale*upscale)
        # out[oh, ow] where oh = ih*upscale + (c % upscale), ow = iw*upscale + (c // upscale) % upscale
        # So for given (oh, ow): c % upscale = oh % upscale, (c // upscale) % upscale = ow % upscale
        # c = base_channel * (upscale*upscale) + (ow % upscale) * upscale + (oh % upscale)
        # for base_channel in 0..channels-1
        r = oh % upscale
        s = ow % upscale
        # input channel index for base_channel bc: bc * (upscale*upscale) + s * upscale + r
        # We need to load channels: for bc in range(channels): in_ch = bc * upscale * upscale + s * upscale + r
        # in_channels = channels * upscale * upscale
        # channels = in_channels // (upscale * upscale)
        channels = in_channels // (upscale * upscale)

        # Load all channel values for this pixel
        # in_ch for bc=0..channels-1: bc * (upscale*upscale) + s * upscale + r
        # These are strided by (upscale*upscale) in the channel dim
        bc = tl.arange(0, BLOCK)
        mask_bc = bc < channels
        in_ch = bc * (upscale * upscale) + s * upscale + r
        # input layout: [batch, in_channels, height, width]
        # index = b * in_channels * height * width + in_ch * height * width + ih * width + iw
        vals = tl.load(
            x_ptr + (b * in_channels + in_ch) * height * width + ih * width + iw,
            mask=mask_bc, other=0.0,
        )
        # bucketize: count of boundaries < val
        # boundaries is num_boundaries long
        nb = tl.arange(0, BLOCK)
        mask_nb = nb < num_boundaries
        bounds = tl.load(boundaries_ptr + nb, mask=mask_nb, other=1e30)
        # result = sum over boundaries of (bound < val)
        # vals shape [BLOCK], bounds shape [BLOCK]
        # We need for each bc: count of bounds < vals[bc]
        # Do it via broadcasting: vals[bc, None] > bounds[None, nb]
        # But BLOCK may be larger than needed; use masked compare
        compare = vals[:, None] > bounds[None, :]
        result = tl.sum(compare.to(tl.int32), axis=1)
        # store: out layout [batch, channels, out_h, out_w]
        # out index = b * channels * out_h * out_w + bc * out_h * out_w + oh * out_w + ow
        tl.store(
            out_ptr + (b * channels + bc) * out_h * out_w + oh * out_w + ow,
            result,
            mask=mask_bc,
        )


class ModelNew(nn.Module):
    def __init__(self, upscale_factor, boundaries):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.boundaries = torch.tensor(boundaries, dtype=torch.float32)

    def forward(self, x):
        batch, in_channels, height, width = x.shape
        upscale = self.upscale_factor
        channels = in_channels // (upscale * upscale)
        out_h = height * upscale
        out_w = width * upscale
        out = torch.empty((batch, channels, out_h, out_w), dtype=torch.int64, device=x.device)
        num_boundaries = self.boundaries.shape[0]
        # total pixels = batch * out_h * out_w
        total = batch * out_h * out_w
        # Use a grid of min(total, 256) programs, loop with num_programs
        grid_size = min(total, 256)
        _pixel_shuffle_bucketize_kernel[(grid_size,)](
            x, out, self.boundaries,
            batch, in_channels, height, width,
            upscale, num_boundaries,
            BLOCK=8,
        )
        return out
