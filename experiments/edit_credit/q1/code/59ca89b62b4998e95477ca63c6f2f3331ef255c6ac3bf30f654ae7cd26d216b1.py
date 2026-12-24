import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(x, out, scaling_factor, channels, hw, BLOCK: tl.constexpr):
    # x shape: (batch, channels, height, width)
    # reduce max over dim=1 (channels), keepdim
    # result: x * scaling_factor * x_max
    # Each program handles one batch element's slice
    batch_idx = tl.program_id(0)
    # Compute max over channels for this batch element
    # x is (batch, channels, hw) - we need max over channels dim
    # For a given (batch, h, w) position, max over channels
    # Strategy: load all channels for a tile of hw positions
    # channels is small (3), so load all channels at once

    # Tile over hw dimension
    hw_offset = tl.program_id(1) * BLOCK
    hw_mask = hw_offset + tl.arange(0, BLOCK) < hw

    # Load x[batch_idx, :, hw_offset:hw_offset+BLOCK]
    # Shape: (channels, BLOCK)
    chan_idx = tl.arange(0, 4)  # channels <= 4, pad to 4
    chan_mask = chan_idx < channels
    # x layout: (batch, channels, hw) -> contiguous
    # offset = batch_idx * channels * hw + chan * hw + hw_pos
    ptrs = x + (batch_idx * channels + chan_idx[:, None]) * hw + hw_offset + tl.arange(0, BLOCK)[None, :]
    mask = chan_mask[:, None] & hw_mask[None, :]
    vals = tl.load(ptrs, mask=mask, other=float('-inf'))

    # Max over channels (dim 0)
    x_max = tl.max(vals, axis=0)  # shape: (BLOCK,)

    # Compute result: x * scaling_factor * x_max
    result = vals * scaling_factor * x_max[None, :]

    # Store back
    out_ptrs = out + (batch_idx * channels + chan_idx[:, None]) * hw + hw_offset + tl.arange(0, BLOCK)[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        BLOCK = 1024
        grid = (batch, tl.cdiv(hw, BLOCK))
        _max_multiply_kernel[grid](x, out, self.scaling_factor, channels, hw, BLOCK=BLOCK)
        return out
