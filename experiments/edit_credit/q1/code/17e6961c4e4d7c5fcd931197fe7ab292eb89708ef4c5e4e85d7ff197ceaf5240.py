import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(x_ptr, out_ptr, channels, height, width,
                     BLOCK_HW: tl.constexpr):
    # x shape: (batch, channels, height, width)
    # GLU along dim=1 (channels): split into two halves of channels//2
    # result[b, h, w] = amax over c of (first_half * sigmoid(second_half))
    b = tl.program_id(0)
    hw_id = tl.program_id(1)

    half = channels // 2
    # total hw elements = height * width
    # each program handles a tile of BLOCK_HW hw positions
    hw_start = hw_id * BLOCK_HW
    hw_end = tl.minimum(hw_start + BLOCK_HW, height * width)

    # accumulate max over channels for each hw position in this tile
    # load tile of hw positions
    hw_offsets = hw_start + tl.arange(0, BLOCK_HW)
    hw_mask = hw_offsets < height * width

    # result for each hw position: max over c in [0, half) of x[b, c, hw] * sigmoid(x[b, c+half, hw])
    # We iterate over channels in chunks
    result = tl.full([BLOCK_HW], float('-inf'), dtype=tl.float32)

    for c_start in range(0, half, 1):
        # load x[b, c_start, hw_tile] and x[b, c_start+half, hw_tile]
        # x is (batch, channels, height, width), contiguous
        # index = b * channels * height * width + c * height * width + hw
        base = b * channels * height * width
        idx1 = base + c_start * height * width + hw_offsets
        idx2 = base + (c_start + half) * height * width + hw_offsets
        a = tl.load(x_ptr + idx1, mask=hw_mask, other=0.0)
        bval = tl.load(x_ptr + idx2, mask=hw_mask, other=0.0)
        # GLU: a * sigmoid(bval)
        glu_val = a * tl.sigmoid(bval)
        result = tl.maximum(result, glu_val)

    # store result
    out_offsets = b * height * width + hw_offsets
    tl.store(out_ptr + out_offsets, result, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch, channels, height, width = x.shape
        out = torch.empty(batch, height, width, device=x.device, dtype=x.dtype)

        # Choose BLOCK_HW to cover height*width with reasonable grid
        # height*width = 256*256 = 65536
        # Use BLOCK_HW = 256, so grid_hw = 65536/256 = 256
        BLOCK_HW = 256
        grid_hw = (height * width + BLOCK_HW - 1) // BLOCK_HW
        grid = (batch, grid_hw)

        _glu_amax_kernel[grid](
            x, out, channels, height, width,
            BLOCK_HW=BLOCK_HW,
        )
        return out
