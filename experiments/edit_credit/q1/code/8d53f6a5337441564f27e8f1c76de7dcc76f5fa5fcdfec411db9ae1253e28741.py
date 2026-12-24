import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_argmax_kernel(x_ptr, out_ptr, num_channels, height_width, threshold):
    batch = tl.program_id(0)
    # each program handles one batch element
    # x shape: (batch_size, num_channels, height, width)
    # for each batch, we have num_channels * height_width elements
    # apply relu6 then argmax over dim=1 (num_channels)
    # x[batch, c, h*w] for c in range(num_channels)
    # We need to find argmax over c for each (h,w) position
    # Result shape: (batch_size, height, width)
    # For each position (h*w index), find which channel has max relu6 value

    # Load all channels for this batch: (num_channels, height_width)
    # Process in tiles over height_width
    # Since num_channels is small (3), load all channels at once
    # and process height_width in tiles

    # For each tile of height_width positions:
    # load (num_channels, tile_size) and compute argmax over axis 0

    TILE_SIZE = 32
    for offset in range(0, height_width, TILE_SIZE):
        cols = offset + tl.arange(0, TILE_SIZE)
        mask = cols < height_width
        # Load (num_channels, TILE_SIZE)
        # x_ptr + batch * num_channels * height_width + c * height_width + cols
        vals = tl.load(
            x_ptr + batch * num_channels * height_width
            + tl.arange(0, num_channels)[:, None] * height_width
            + cols[None, :],
            mask=mask[None, :],
            other=-float('inf')
        )
        # Apply relu6: min(max(x, 0), threshold)
        vals = tl.minimum(tl.maximum(vals, 0.0), threshold)
        # Argmax over channel dimension (axis 0)
        max_val = tl.max(vals, axis=0)
        # Find which channel has the max
        # Compare each channel to max
        is_max = (vals == max_val[None, :])
        # Take the first (lowest index) channel that is max
        # Use argmax semantics: first occurrence
        # Multiply by index and take min of non-max as large, max as index
        channel_idx = tl.arange(0, num_channels)[:, None]
        # Set non-max to large value, max to its index
        result_idx = tl.where(is_max, channel_idx, num_channels)
        argmax_result = tl.min(result_idx, axis=0)
        # Store to out[batch, cols]
        tl.store(out_ptr + batch * height_width + cols, argmax_result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, relu6_threshold):
        super().__init__()
        self.num_channels = num_channels
        self.relu6_threshold = relu6_threshold

    def forward(self, x):
        batch_size = x.shape[0]
        num_channels = x.shape[1]
        height_width = x.shape[2] * x.shape[3]
        out = torch.empty((batch_size, height_width), device=x.device, dtype=torch.int64)
        _relu6_argmax_kernel[(batch_size,)](
            x, out, num_channels, height_width, self.relu6_threshold
        )
        return out.reshape(x.shape[0], x.shape[2], x.shape[3])
