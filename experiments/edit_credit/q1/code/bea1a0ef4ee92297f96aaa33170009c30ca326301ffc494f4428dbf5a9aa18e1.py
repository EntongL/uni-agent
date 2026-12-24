import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr, channels, hw, batch_size, HW_TILE: tl.constexpr, CHANNELS: tl.constexpr):
    batch_idx = tl.program_id(0)
    if batch_idx >= batch_size:
        return

    for hw_offset in range(0, hw, HW_TILE):
        hw_idx = hw_offset + tl.arange(0, HW_TILE)
        mask = hw_idx < hw

        # Load all channels at once: shape (CHANNELS, HW_TILE)
        # x layout: (batch, channels, hw)
        # For channel c, hw position h: x_ptr + batch_idx * channels * hw + c * hw + h
        c_idx = tl.arange(0, CHANNELS)
        # Load (CHANNELS, HW_TILE) block
        vals = tl.load(x_ptr + batch_idx * channels * hw + c_idx[:, None] * hw + hw_idx[None, :],
                       mask=mask[None, :], other=0.0)
        # silu: x * sigmoid(x)
        silu_vals = vals * tl.sigmoid(vals)
        # Find argmax over channel dimension (dim 0)
        max_val = tl.max(silu_vals, axis=0)
        # Compare each channel to max to find which one(s) achieve max
        # torch.argmax returns first max, so we need to find the first channel with max value
        # eq mask: (CHANNELS, HW_TILE)
        eq = (silu_vals == max_val[None, :])
        # For each hw position, find the first channel that equals max
        # Use a trick: multiply by channel index and take min of matching channels
        # Channels that match get their index, others get a large value
        channel_indices = c_idx[:, None]  # (CHANNELS, 1)
        masked_idx = tl.where(eq, channel_indices, CHANNELS)  # non-matching get CHANNELS (large)
        result = tl.min(masked_idx, axis=0)  # (HW_TILE,)

        tl.store(out_ptr + batch_idx * hw + hw_idx, result.to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        hw = height * width
        out = torch.empty((batch_size, height, width), device=x.device, dtype=torch.int64)
        _silu_argmax_kernel[(batch_size,)](x, out, channels, hw, batch_size, HW_TILE=128, CHANNELS=channels)
        return out
