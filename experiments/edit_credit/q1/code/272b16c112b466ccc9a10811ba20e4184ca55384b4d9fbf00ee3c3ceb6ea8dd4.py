import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool_kernel(x_ptr, out_ptr, HW, HWout, BLOCK: tl.constexpr):
    # x: [batch, channels, height, width] contiguous
    # out: [batch, channels, height//2, width//2]
    # each program handles one (batch, channel) plane
    plane = tl.program_id(0)
    # x plane offset
    x_off = plane * HW
    # out plane offset
    out_off = plane * HWout
    # loop over output rows
    for oy in range(0, tl.cdiv(HWout, BLOCK)):
        # output row index
        orow = oy * BLOCK + tl.arange(0, BLOCK)
        orow_mask = orow < (HWout // tl.cdiv(HWout, BLOCK))  # not quite right, use width
        # Actually let's do this differently

@triton.jit
def _hardtanh_maxpool2d_kernel(x_ptr, out_ptr, height, width, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # x: [batch, channels, height, width]
    # out: [batch, channels, height//2, width//2]
    # Each program handles one (batch, channel) plane
    plane = tl.program_id(0)
    x_base = x_ptr + plane * height * width
    out_base = out_ptr + plane * (height // 2) * (width // 2)

    # Process the entire plane in one go if it fits, otherwise tile
    # For 256x256 input -> 128x128 output
    # Load 2x2 blocks and compute max
    # Tile the output space
    for oy_start in range(0, height // 2, BLOCK_H):
        for ox_start in range(0, width // 2, BLOCK_W):
            # Output tile indices
            oy = oy_start + tl.arange(0, BLOCK_H)
            ox = ox_start + tl.arange(0, BLOCK_W)
            # Input indices: 2x2 block for each output element
            # input row: 2*oy, 2*oy+1
            # input col: 2*ox, 2*ox+1
            in_row0 = 2 * oy
            in_row1 = 2 * oy + 1
            in_col0 = 2 * ox
            in_col1 = 2 * ox + 1

            # Load 2x2 blocks
            v00 = tl.load(x_base + in_row0[:, None] * width + in_col0[None, :], mask=(in_row0 < height)[:, None], other=0)
            v01 = tl.load(x_base + in_row0[:, None] * width + in_col1[None, :], mask=(in_row0 < height)[:, None], other=0)
            v10 = tl.load(x_base + in_row1[:, None] * width + in_col0[None, :], mask=(in_row1 < height)[:, None], other=0)
            v11 = tl.load(x_base + in_row1[:, None] * width + in_col1[None, :], mask=(in_row1 < height)[:, None], other=0)

            # Hardtanh: clamp to [-1, 1]
            v00 = tl.minimum(tl.maximum(v00, -1.0), 1.0)
            v01 = tl.minimum(tl.maximum(v01, -1.0), 1.0)
            v10 = tl.minimum(tl.maximum(v10, -1.0), 1.0)
            v11 = tl.minimum(tl.maximum(v11, -1.0), 1.0)

            # Max pool
            result = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

            # Store
            tl.store(out_base + oy[:, None] * (width // 2) + ox[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty((batch, channels, height // 2, width // 2), device=x.device, dtype=x.dtype)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (batch * channels,)
        _hardtanh_maxpool2d_kernel[grid](x, out, height, width, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
