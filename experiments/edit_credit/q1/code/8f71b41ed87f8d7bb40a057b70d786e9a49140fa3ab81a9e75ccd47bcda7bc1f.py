import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_sum_kernel(x_ptr, out_ptr, batch_size, in_channels, height, width, upscale_factor,
                              BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles one batch element and a tile of the output spatial dims
    n = tl.program_id(0)
    tile_h = tl.program_id(1)
    tile_w = tl.program_id(2)

    out_h = height * upscale_factor
    out_w = width * upscale_factor

    # Output tile coordinates
    h_start = tile_h * BLOCK_H
    w_start = tile_w * BLOCK_W

    # Output spatial indices for this tile
    h_idx = h_start + tl.arange(0, BLOCK_H)
    w_idx = w_start + tl.arange(0, BLOCK_W)

    # For each output position (H, W):
    #   h = H // r, i = H % r
    #   w = W // r, j = W % r
    #   result = sum_{ch=0}^{C-1} x[n, ch*r*r + i*r + j, h, w]
    # where C = in_channels // (r*r)

    r = upscale_factor
    r2 = r * r
    C = in_channels // r2  # number of base channels (32)

    # h and w in input space
    h_in = h_idx // r  # shape (BLOCK_H,)
    w_in = w_idx // r  # shape (BLOCK_W,)
    i_idx = h_idx % r  # shape (BLOCK_H,)
    j_idx = w_idx % r  # shape (BLOCK_W,)

    # We need to sum over ch=0..C-1: x[n, ch*r2 + i*r + j, h_in, w_in]
    # For a given output pixel (H,W), the channel index is ch*r2 + i*r + j
    # where i depends on H and j depends on W.

    # Since BLOCK_H and BLOCK_W are small, we can loop over channels
    # and accumulate.

    # h_in is (BLOCK_H,), w_in is (BLOCK_W,)
    # i_idx is (BLOCK_H,), j_idx is (BLOCK_W,)
    # channel offset for this pixel: i*r + j  (shape (BLOCK_H, BLOCK_W) via broadcasting)
    channel_offset = (i_idx[:, None] * r + j_idx[None, :])  # (BLOCK_H, BLOCK_W)

    # For each ch in 0..C-1, load x[n, ch*r2 + channel_offset, h_in[:,None], w_in[None,:]]
    # and sum.

    # h_in[:, None] is (BLOCK_H, 1), w_in[None, :] is (1, BLOCK_W)
    # channel index: ch*r2 + channel_offset  (BLOCK_H, BLOCK_W)

    # Load input: x is (batch, in_channels, height, width)
    # x[n, ch, h, w] is at offset: n * in_channels * height * width + ch * height * width + h * width + w

    stride_n = in_channels * height * width
    stride_c = height * width
    stride_h = width

    result = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    for ch in range(C):
        # channel index for each pixel in the tile
        ch_idx = ch * r2 + channel_offset  # (BLOCK_H, BLOCK_W)
        # input spatial coords
        h_coord = h_in[:, None]  # (BLOCK_H, 1)
        w_coord = w_in[None, :]  # (1, BLOCK_W)

        # pointer offset
        offset = n * stride_n + ch_idx * stride_c + h_coord * stride_h + w_coord
        # Load: (BLOCK_H, BLOCK_W)
        vals = tl.load(x_ptr + offset)
        result += vals

    # Store to output: out[n, 0, H, W]
    # out is (batch, 1, out_h, out_w)
    out_offset = n * out_h * out_w + h_idx[:, None] * out_w + w_idx[None, :]
    tl.store(out_ptr + out_offset, result)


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

        BLOCK_H = 16
        BLOCK_W = 16

        grid = (batch_size, out_h // BLOCK_H, out_w // BLOCK_W)

        _pixelshuffle_sum_kernel[grid](
            x, out, batch_size, in_channels, height, width, r,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
