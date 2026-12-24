import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(x_ptr, out_ptr,
                                   num_h, num_w, in_channels,
                                   kh: tl.constexpr, kw: tl.constexpr,
                                   tile_h: tl.constexpr, tile_w: tl.constexpr):
    spatial_id = tl.program_id(0)
    bc_id = tl.program_id(1)

    batch = bc_id // in_channels
    channel = bc_id % in_channels

    num_w_tiles = tl.cdiv(num_w, tile_w)
    h_tile = spatial_id // num_w_tiles
    w_tile = spatial_id % num_w_tiles

    out_h = h_tile * tile_h + tl.arange(0, tile_h)
    out_w = w_tile * tile_w + tl.arange(0, tile_w)

    height = num_h * kh
    width = num_w * kw

    base = x_ptr + batch * in_channels * height * width + channel * height * width

    result = tl.zeros((tile_h, tile_w), dtype=x_ptr.dtype.element_ty)

    for ih in range(kh):
        for iw in range(kw):
            in_h = out_h * kh + ih
            in_w = out_w * kw + iw
            mask_h = in_h < height
            mask_w = in_w < width
            mask = mask_h[:, None] & mask_w[None, :]
            vals = tl.load(base + in_h[:, None] * width + in_w[None, :],
                           mask=mask, other=float('-inf'))
            result = tl.maximum(result, vals)

    # LeakyReLU: f(x) = x if x > 0 else 0.01 * x
    result = tl.where(result > 0, result, 0.01 * result)

    # ELU: f(x) = x if x > 0 else exp(x) - 1
    result = tl.where(result > 0, result, tl.exp(result) - 1)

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
        num_h_tiles = (num_h + tile_h - 1) // tile_h
        num_w_tiles = (num_w + tile_w - 1) // tile_w

        grid = (num_h_tiles * num_w_tiles, batch * channels)

        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            num_h, num_w, channels,
            kh=self.kh, kw=self.kw,
            tile_h=tile_h, tile_w=tile_w,
        )

        return out
