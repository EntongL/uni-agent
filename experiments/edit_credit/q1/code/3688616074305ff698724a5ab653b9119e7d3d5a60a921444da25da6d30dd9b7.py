import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_sum_kernel(x_ptr, out_ptr,
                               batch_size, in_channels, height, width,
                               upscale_factor,
                               BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Output shape: (batch, 1, height*r, width*r)
    # Each program handles a BLOCK_H x BLOCK_W tile of output spatial dims for one batch.
    #
    # PixelShuffle: input (N, C*r^2, H, W) -> output (N, C, H*r, W*r)
    # output[n, c, h*r+i, w*r+j] = input[n, c*r^2 + i*r + j, h, w]
    #
    # Sum over dim=1 (C dim of output):
    #   result[n, 0, oh, ow] = sum_c input[n, c*r^2 + i*r + j, h, w]
    # where h = oh//r, w = ow//r, i = oh%r, j = ow%r
    #
    # For a BLOCK_H x BLOCK_W tile starting at (oh_start, ow_start):
    # If BLOCK_H and BLOCK_W are multiples of r, then within the tile:
    #   h = oh_start // r + dh // r  (constant offset + dh//r)
    #   w = ow_start // r + dw // r
    #   i = (oh_start + dh) % r
    #   j = (ow_start + dw) % r
    #
    # We sum over c in [0, C) where C = in_channels // (r*r)
    # For each c: channel_idx = c*r^2 + i*r + j
    # This is a 2D gather from the input.

    n = tl.program_id(0)
    tile_h = tl.program_id(1)
    tile_w = tl.program_id(2)

    r = upscale_factor
    out_h = height * r
    out_w = width * r

    oh_start = tile_h * BLOCK_H
    ow_start = tile_w * BLOCK_W

    # 2D index vectors for the tile
    dh = tl.arange(0, BLOCK_H)
    dw = tl.arange(0, BLOCK_W)

    oh = oh_start + dh  # (BLOCK_H,)
    ow = ow_start + dw  # (BLOCK_W,)

    # Source spatial coords
    h = oh // r  # (BLOCK_H,)
    w = ow // r  # (BLOCK_W,)
    i = oh % r   # (BLOCK_H,)
    j = ow % r   # (BLOCK_W,)

    # For each c, we need: input[n, c*r^2 + i*r + j, h, w]
    # channel_idx[c, dh, dw] = c*r^2 + i[dh]*r + j[dw]
    # We'll accumulate over c.
    num_c = in_channels // (r * r)

    # Base offset for this batch in the input
    base = n * in_channels * height * width

    total = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    for c in range(num_c):
        # channel indices: (BLOCK_H, 1) * r + (1, BLOCK_W)
        # channel_idx = c*r^2 + i*r + j  where i is (BLOCK_H,), j is (BLOCK_W,)
        ch = c * r * r + i * r + j[None, :]  # (BLOCK_H, BLOCK_W)
        # spatial: h is (BLOCK_H,), w is (BLOCK_W,)
        # input offset: base + ch * height * width + h * width + w
        # h * width: (BLOCK_H, 1), w: (1, BLOCK_W)
        offsets = base + ch * height * width + h[:, None] * width + w[None, :]
        vals = tl.load(x_ptr + offsets)
        total += vals

    # Store: out[n, 0, oh, ow]
    out_base = n * out_h * out_w
    out_offsets = out_base + oh[:, None] * out_w + ow[None, :]
    tl.store(out_ptr + out_offsets, total)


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

        # BLOCK_H and BLOCK_W must be multiples of r for clean tiling
        # batch=16, out_h=128, out_w=128, r=2
        # BLOCK_H=8, BLOCK_W=8: grid = (16, 16, 16) = 4096
        BLOCK_H = 8
        BLOCK_W = 8
        grid = (batch_size, out_h // BLOCK_H, out_w // BLOCK_W)
        _pixel_shuffle_sum_kernel[grid](
            x, out,
            batch_size, in_channels, height, width,
            r,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
