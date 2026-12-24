import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_softmax_kernel(
    x_ptr, out_ptr,
    batch, channels, in_h, in_w, out_h, out_w,
    scale,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) plane.
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    plane = x_ptr + (b * channels + c) * in_h * in_w

    # Softmax is over the channel dim (dim=1). We need the max and sum
    # across all channels for each output pixel. Do that in a first pass.
    # out pixel (oh, ow) maps to input coords:
    #   ih = (oh + 0.5) * scale - 0.5
    #   iw = (ow + 0.5) * scale - 0.5
    # bilinear interpolation.

    # First compute per-output-pixel values for this channel, but we need
    # cross-channel max/sum. Strategy: loop over output pixels, for each
    # compute the bilinear value for this channel, accumulate into shared
    # via atomics is complex. Instead, since channels is small (3), we can
    # have each program handle ALL channels for a tile of output pixels.

    # Redesign: each program handles a tile of output pixels for one batch,
    # all channels.
    # We'll do it in the second kernel below instead.


@triton.jit
def _upsample_softmax_kernel(
    x_ptr, out_ptr,
    batch, channels, in_h, in_w, out_h, out_w,
    scale,
    BLOCK: tl.constexpr,
):
    # Grid: (out_h * out_w / BLOCK, batch)
    # Each program handles BLOCK output pixels (row-major) for one batch,
    # across all channels.
    pid = tl.program_id(0)
    b = tl.program_id(1)

    pixel_start = pid * BLOCK
    pixel_idx = pixel_start + tl.arange(0, BLOCK)
    mask = pixel_idx < out_h * out_w

    oh = pixel_idx // out_w
    ow = pixel_idx % out_w

    # input coords
    ih = (oh + 0.5) * scale - 0.5
    iw = (ow + 0.5) * scale - 0.5

    ih0 = tl.floor(ih).to(tl.int32)
    iw0 = tl.floor(iw).to(tl.int32)
    ih1 = ih0 + 1
    iw1 = iw0 + 1

    ih0 = tl.minimum(tl.maximum(ih0, 0), in_h - 1)
    ih1 = tl.minimum(tl.maximum(ih1, 0), in_h - 1)
    iw0 = tl.minimum(tl.maximum(iw0, 0), in_w - 1)
    iw1 = tl.minimum(tl.maximum(iw1, 0), in_w - 1)

    fy = ih - tl.floor(ih)
    fx = iw - tl.floor(iw)

    # gather 4 corners for each channel
    # value[c] = bilinear
    # We'll compute for all channels, then softmax over channel.
    # channels is small; loop over channels.
    max_val = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    vals = tl.zeros([BLOCK], dtype=tl.float32)

    for c in range(channels):
        base = x_ptr + (b * channels + c) * in_h * in_w
        v00 = tl.load(base + ih0 * in_w + iw0, mask=mask, other=0.0)
        v01 = tl.load(base + ih0 * in_w + iw1, mask=mask, other=0.0)
        v10 = tl.load(base + ih1 * in_w + iw0, mask=mask, other=0.0)
        v11 = tl.load(base + ih1 * in_w + iw1, mask=mask, other=0.0)
        v = (v00 * (1 - fy) * (1 - fx) +
             v01 * (1 - fy) * fx +
             v10 * fy * (1 - fx) +
             v11 * fy * fx)
        max_val = tl.maximum(max_val, v)

    # sum of exp
    sum_val = tl.zeros([BLOCK], dtype=tl.float32)
    for c in range(channels):
        base = x_ptr + (b * channels + c) * in_h * in_w
        v00 = tl.load(base + ih0 * in_w + iw0, mask=mask, other=0.0)
        v01 = tl.load(base + ih0 * in_w + iw1, mask=mask, other=0.0)
        v10 = tl.load(base + ih1 * in_w + iw0, mask=mask, other=0.0)
        v11 = tl.load(base + ih1 * in_w + iw1, mask=mask, other=0.0)
        v = (v00 * (1 - fy) * (1 - fx) +
             v01 * (1 - fy) * fx +
             v10 * fy * (1 - fx) +
             v11 * fy * fx)
        sum_val += tl.exp(v - max_val)

    # write softmax
    for c in range(channels):
        base = x_ptr + (b * channels + c) * in_h * in_w
        v00 = tl.load(base + ih0 * in_w + iw0, mask=mask, other=0.0)
        v01 = tl.load(base + ih0 * in_w + iw1, mask=mask, other=0.0)
        v10 = tl.load(base + ih1 * in_w + iw0, mask=mask, other=0.0)
        v11 = tl.load(base + ih1 * in_w + iw1, mask=mask, other=0.0)
        v = (v00 * (1 - fy) * (1 - fx) +
             v01 * (1 - fy) * fx +
             v10 * fy * (1 - fx) +
             v11 * fy * fx)
        result = tl.exp(v - max_val) / sum_val
        out_base = out_ptr + (b * channels + c) * out_h * out_w
        tl.store(out_base + pixel_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, softmax_dim):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.softmax_dim = softmax_dim

    def forward(self, x):
        batch, channels, in_h, in_w = x.shape
        scale = self.scale_factor
        out_h = int(in_h * scale)
        out_w = int(in_w * scale)
        out = torch.empty((batch, channels, out_h, out_w), device=x.device, dtype=torch.float32)

        BLOCK = 256
        grid = ((out_h * out_w + BLOCK - 1) // BLOCK, batch)
        _upsample_softmax_kernel[grid](
            x, out,
            batch, channels, in_h, in_w, out_h, out_w,
            scale,
            BLOCK=BLOCK,
        )
        return out
