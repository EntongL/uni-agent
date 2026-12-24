import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, out_ptr, weight_ptr, channels, hw, batch_size):
    # Each program handles one batch element
    b = tl.program_id(0)
    # Load the weight (scalar for num_parameters=1)
    w = tl.load(weight_ptr)
    # Process the batch element: shape (channels, height, width)
    # Total elements per batch: channels * hw
    total = channels * hw
    # Load all elements for this batch
    offs = tl.arange(0, 4096)
    mask = offs < total
    x = tl.load(x_ptr + b * total + offs, mask=mask, other=0.0)
    # PReLU: x if x > 0 else w * x
    result = tl.where(x > 0, x, w * x)
    # Normalize along dim=1 (channels dimension)
    # Reshape to (channels, hw) for normalization along channels
    # We need to compute norm per (height, width) position across channels
    # Total = channels * hw, so for each hw position, we have channels values
    # Let's do this differently: process per hw position

    # Actually, let's reload and process properly
    # For each hw position h (0..hw-1), we have channels values at indices [h*channels : (h+1)*channels]
    # Wait, the shape is (channels, height, width), so dim=1 is height
    # F.normalize(x, p=2, dim=1) normalizes along the height dimension
    # So for each (batch, channel, width) position, we normalize across height

    # Let me reconsider: shape is (batch, channels, height, width)
    # dim=1 is channels! So we normalize across channels for each (batch, height, width)
    # For each (b, h, w), we have channels values: x[b, :, h, w]
    # In flat memory: x[b * channels * hw + c * hw + h * width + w] for c in range(channels)

    # Let's process per (h, w) position
    # For a given (h, w), the channels values are at:
    # x[b * channels * hw + c * hw + h * width + w] for c in 0..channels-1
    # These are strided by hw in memory

    # Process all hw positions in tiles
    hw_tile_size = 64
    for hw_start in range(0, hw, hw_tile_size):
        hw_offs = hw_start + tl.arange(0, hw_tile_size)
        hw_mask = hw_offs < hw
        # For each hw position, load channels values
        # Index: b * channels * hw + c * hw + hw_pos
        # Shape: (channels, hw_tile_size)
        c_offs = tl.arange(0, 32)  # channels=16, use 32 for power of 2
        c_mask = c_offs < channels
        # 2D load: (channels, hw_tile_size)
        indices = b * channels * hw + c_offs[:, None] * hw + hw_offs[None, :]
        mask2d = c_mask[:, None] & hw_mask[None, :]
        x_tile = tl.load(x_ptr + indices, mask=mask2d, other=0.0)
        # PReLU
        y_tile = tl.where(x_tile > 0, x_tile, w * x_tile)
        # Normalize along channels (axis 0)
        sq_sum = tl.sum(y_tile * y_tile, axis=0)
        norm = tl.sqrt(sq_sum)
        # Avoid division by zero
        norm = tl.where(norm == 0, 1, norm)
        y_norm = y_tile / norm[None, :]
        # Store back
        tl.store(out_ptr + indices, y_norm, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size, channels, height, width = x.shape
        hw = height * width
        grid = (batch_size,)
        _prelu_normalize_kernel[grid](x, out, self.weight, channels, hw, batch_size)
        return out
