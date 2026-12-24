import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr, channels, hw, batch_size):
    batch_idx = tl.program_id(0)
    if batch_idx >= batch_size:
        return
    # Each program handles one batch element: reduce over channels * hw
    # x shape: (batch, channels, height, width), argmax over dim=1 (channels)
    # So for each (h, w) position, we find argmax over channels
    # Output shape: (batch, height, width)
    # Total elements per batch: channels * hw
    # We need argmax over dim=1, so output is (batch, height, width)
    # For each (h,w), find which channel has max silu value

    # Load all channels for this batch: (channels, hw)
    # channels=3, hw=1024
    # We'll process in tiles over hw
    hw_tile = 128
    best_val = tl.full([hw_tile], float('-inf'), dtype=tl.float32)
    best_idx = tl.zeros([hw_tile], dtype=tl.int64)

    for c in range(channels):
        for hw_offset in range(0, hw, hw_tile):
            hw_idx = hw_offset + tl.arange(0, hw_tile)
            mask = hw_idx < hw
            # x is (batch, channels, hw), so offset = batch_idx * channels * hw + c * hw + hw_idx
            vals = tl.load(x_ptr + batch_idx * channels * hw + c * hw + hw_idx, mask=mask, other=float('-inf'))
            # silu: x * sigmoid(x)
            silu_vals = vals * tl.sigmoid(vals)
            # update best
            better = silu_vals > best_val
            best_val = tl.where(better, silu_vals, best_val)
            best_idx = tl.where(better, c, best_idx)

    # Store result: out shape (batch, height, width) = (batch, hw)
    for hw_offset in range(0, hw, hw_tile):
        hw_idx = hw_offset + tl.arange(0, hw_tile)
        mask = hw_idx < hw
        tl.store(out_ptr + batch_idx * hw + hw_idx, best_idx, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        hw = height * width
        out = torch.empty((batch_size, height, width), device=x.device, dtype=torch.int64)
        _silu_argmax_kernel[(batch_size,)](x, out, channels, hw, batch_size)
        return out
