import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(x_ptr, out_ptr,
                                   num_h, num_w, in_channels,
                                   kh: tl.constexpr, kw: tl.constexpr,
                                   tile_h: tl.constexpr, tile_w: tl.constexpr):
    # Each program handles one (batch, channel) and a tile of output spatial dims
    pid = tl.program_id(0)
    # grid: (num_h_tiles * num_w_tiles, in_channels * batch)
    # We'll use a 2D grid: axis0 = spatial tile index, axis1 = (batch, channel)
    spatial_id = tl.program_id(0)
    bc_id = tl.program_id(1)

    batch = bc_id // in_channels
    channel = bc_id % in_channels

    num_w_tiles = tl.cdiv(num_w, tile_w)
    h_tile = spatial_id // num_w_tiles
    w_tile = spatial_id % num_w_tiles

    # Output spatial offsets for this tile
    out_h = h_tile * tile_h + tl.arange(0, tile_h)
    out_w = w_tile * tile_w + tl.arange(0, tile_w)

    # Input spatial range: [out_h * kh, out_h * kh + kh) x [out_w * kw, out_w * kw + kw)
    # For each output pixel, we need max over kh x kw window
    # Input h range: out_h * kh to out_h * kh + kh - 1
    # Input w range: out_w * kw to out_w * kw + kw - 1

    # Base input pointer for this batch/channel
    # x shape: (batch, in_channels, height, width)
    # stride: batch = in_channels * height * width, channel = height * width, h = width, w = 1
    height = num_h * kh  # original height
    width = num_w * kw   # original width

    base = x_ptr + batch * in_channels * height * width + channel * height * width

    # For each output pixel (oh, ow), input window is [oh*kh, oh*kh+kh) x [ow*kw, ow*kw+kw)
    # We compute the max over the window for each output pixel in the tile

    # Result tile: tile_h x tile_w
    result = tl.zeros((tile_h, tile_w), dtype=x_ptr.dtype.element_ty)

    for ih in range(kh):
        for iw in range(kw):
            # Input position for this output tile
            in_h = out_h * kh + ih
            in_w = out_w * kw + iw
            # Load the input tile
            mask_h = in_h < height
            mask_w = in_w < width
            mask = mask_h[:, None] & mask_w[None, :]
            vals = tl.load(base + in_h[:, None] * width + in_w[None, :],
                           mask=mask, other=float('-inf'))
            result = tl.maximum(result, vals)

    # Apply LeakyReLU: f(x) = x if x > 0 else 0.01 * x
    result = tl.where(result > 0, result, 0.01 * result)

    # Apply ELU: f(x) = x if x > 0 else expm1(x)
    result = tl.where(result > 0, result, tl.exp(result) - 1)

    # Store output
    out_h_mask = out_h < num_h
    out_w_mask = out_w < num_w
    out_mask = out_h_mask[:, None] & out_w_mask[None, :]
    out_base = out_ptr + batch * in_channels * num_h * num_w + channel * num_h * num_w
    tl.store(out_base + out_h[:, None] * num_w + out_w[None, :], result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh = kernel_size[0]
            self.kw = kernel_size[1]
        else:
            self.kh = kernel_size
            self.kw = kernel_size

    def forward(self, x):
        batch, channels, height, width = x.shape
        num_h = height // self.kh
        num_w = width // self.kw

        out = torch.empty((batch, channels, num_h, num_w), device=x.device, dtype=x.dtype)

        tile_h = 16
        tile_w = 16
        num_h_tiles = tl.cdiv(num_h, tile_h)
        num_w_tiles = tl.cdiv(num_w, tile_w)

        grid = (num_h_tiles * num_w_tiles, batch * channels)

        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            num_h, num_w, channels,
            kh=self.kh, kw=self.kw,
            tile_h=tile_h, tile_w=tile_w,
        )

        return out
