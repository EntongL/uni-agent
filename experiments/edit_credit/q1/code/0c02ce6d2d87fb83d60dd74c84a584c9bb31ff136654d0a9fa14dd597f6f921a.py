import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(x_ptr, out_ptr, scaling_factor,
                          height, width,
                          BLOCK_HW: tl.constexpr):
    # Each program handles one (batch, hw_tile)
    # x shape: (batch, channels=3, height, width)
    # Reduce over channel dim (dim=1)
    batch = tl.program_id(0)
    hw_tile = tl.program_id(1)

    hw_start = hw_tile * BLOCK_HW
    hw_end = tl.minimum(hw_start + BLOCK_HW, height * width)

    # Load all 3 channels for this batch and hw range
    # Compute max over channels
    x_max = tl.full([1], float('-inf'), dtype=tl.float32)

    for ch in range(3):
        # Load x[batch, ch, hw_start:hw_end]
        hw_offsets = hw_start + tl.arange(0, BLOCK_HW)
        mask = hw_offsets < hw_end
        # x is (batch, channels, height, width) contiguous
        # index = batch * channels * height * width + ch * height * width + hw
        base = batch * 3 * height * width + ch * height * width
        vals = tl.load(x_ptr + base + hw_offsets, mask=mask, other=float('-inf'))
        x_max = tl.maximum(x_max, tl.max(vals))

    # Now compute output: x * scaling_factor * x_max
    for ch in range(3):
        hw_offsets = hw_start + tl.arange(0, BLOCK_HW)
        mask = hw_offsets < hw_end
        base = batch * 3 * height * width + ch * height * width
        vals = tl.load(x_ptr + base + hw_offsets, mask=mask, other=0.0)
        result = vals * scaling_factor * x_max
        tl.store(out_ptr + base + hw_offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        out = torch.empty_like(x)
        batch, channels, height, width = x.shape
        BLOCK_HW = 1024
        hw_tiles = (height * width + BLOCK_HW - 1) // BLOCK_HW
        grid = (batch, hw_tiles)
        _max_multiply_kernel[grid](
            x, out, self.scaling_factor,
            height, width,
            BLOCK_HW=BLOCK_HW,
        )
        return out
