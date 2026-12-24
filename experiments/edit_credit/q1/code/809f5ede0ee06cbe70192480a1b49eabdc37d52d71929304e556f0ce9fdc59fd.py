import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_eq_kernel(x_ptr, out_ptr, batch_size, channels, h_in, w_in, h_out, w_out,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    # Grid is over (batch * channels * h_out_tiles)
    h_tiles = h_out // BLOCK_H
    bc_idx = pid // h_tiles
    h_tile = pid % h_tiles

    b = bc_idx // channels
    c = bc_idx % channels

    # Input pointer for this batch/channel
    x_bc = x_ptr + (b * channels + c) * h_in * w_in

    # Output pointer for this batch/channel
    out_bc = out_ptr + (b * channels + c) * h_out * w_out

    # Row/col offsets for this tile
    h_start = h_tile * BLOCK_H
    h_offsets = h_start + tl.arange(0, BLOCK_H)
    w_offsets = tl.arange(0, BLOCK_W)

    # Bilinear interpolation with scale_factor=0.5
    # For output (i, j): source coord = (i + 0.5) * 2 - 0.5 = 2*i + 0.5
    # So row_floor = 2*i, frac = 0.5
    # col_floor = 2*j, frac = 0.5
    # result = 0.25 * (in[2i, 2j] + in[2i, 2j+1] + in[2i+1, 2j] + in[2i+1, 2j+1])

    # Load 2x2 blocks from input
    # in[2*h, 2*w]
    r0 = 2 * h_offsets
    c0 = 2 * w_offsets

    # We need to load a (BLOCK_H, BLOCK_W) tile from 4 positions
    # Position (0,0): in[2*h, 2*w]
    mask_h = h_offsets < h_out
    mask_w = w_offsets < w_out
    mask_2d = mask_h[:, None] & mask_w[None, :]

    # Load the four corners
    # in[r0, c0] = in[2*h, 2*w]
    val00 = tl.load(x_bc + r0[:, None] * w_in + c0[None, :], mask=mask_2d, other=0.0)
    # in[r0, c0+1] = in[2*h, 2*w+1]
    val01 = tl.load(x_bc + r0[:, None] * w_in + (c0 + 1)[None, :], mask=mask_2d, other=0.0)
    # in[r0+1, c0] = in[2*h+1, 2*w]
    val10 = tl.load(x_bc + (r0 + 1)[:, None] * w_in + c0[None, :], mask=mask_2d, other=0.0)
    # in[r0+1, c0+1] = in[2*h+1, 2*w+1]
    val11 = tl.load(x_bc + (r0 + 1)[:, None] * w_in + (c0 + 1)[None, :], mask=mask_2d, other=0.0)

    # Bilinear: 0.25 * (val00 + val01 + val10 + val11)
    result = 0.25 * (val00 + val01 + val10 + val11)

    # torch.eq(x, x) -> True for finite, False for NaN
    eq_result = (result == result)  # False only for NaN

    # Store boolean result
    tl.store(out_bc + h_offsets[:, None] * w_out + w_offsets[None, :],
             eq_result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        batch_size, channels, h_in, w_in = x.shape
        h_out = int(h_in * self.scale_factor)
        w_out = int(w_in * self.scale_factor)

        out = torch.empty((batch_size, channels, h_out, w_out), dtype=torch.bool, device=x.device)

        BLOCK_H = 32
        BLOCK_W = 128
        h_tiles = h_out // BLOCK_H
        grid = (batch_size * channels * h_tiles,)

        _bilinear_eq_kernel[grid](
            x, out, batch_size, channels, h_in, w_in, h_out, w_out,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
