import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, w_ptr, out_ptr, hw, num_channels, BLOCK_HW: tl.constexpr):
    # Each program handles one (batch, channel) slice
    pid = tl.program_id(0)
    batch = pid // num_channels
    channel = pid % num_channels

    # Load PReLU weight for this channel
    w = tl.load(w_ptr + channel)

    # Base pointer for this (batch, channel) slice
    base = x_ptr + (batch * num_channels + channel) * hw

    # Load the entire slice (hw elements)
    # hw = 32*32 = 1024, so we can load it in one go with a block
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < hw
    x = tl.load(base + offs, mask=mask, other=0.0)

    # Apply PReLU: x if x > 0 else w * x
    result = tl.where(x > 0, x, w * x)

    # Normalize along the channel dim (which is this slice of hw elements)
    # F.normalize(x, p=2, dim=1) normalizes along dim=1 (channels)
    # Wait - let me re-read the reference.
    # x shape: (batch_size, channels, height, width) = (128, 16, 32, 32)
    # F.normalize(x, p=2, dim=1) normalizes along dim=1 which is the channels dim
    # So for each (batch, height, width) position, we normalize across channels

    # This means we need a different approach - we need to normalize across channels
    # Let me reconsider the kernel design


@triton.jit
def _prelu_normalize_kernel_v2(x_ptr, w_ptr, out_ptr, batch_size, num_channels, height, width, BLOCK_C: tl.constexpr):
    # Each program handles one (batch, height, width) position
    # and normalizes across the channel dimension
    pid = tl.program_id(0)
    # Total positions: batch_size * height * width
    # pid maps to (batch, h, w)
    bw = height * width
    batch = pid // bw
    hw_idx = pid % bw
    h = hw_idx // width
    w = hw_idx % width

    # Load all channels for this position
    offs = tl.arange(0, BLOCK_C)
    mask = offs < num_channels

    # x is (batch, channels, height, width)
    # For position (batch, h, w), channel c is at:
    # index = (batch * num_channels + c) * height * width + h * width + w
    base_idx = batch * num_channels * height * width + h * width + w
    x = tl.load(x_ptr + base_idx + offs * height * width, mask=mask, other=0.0)

    # Load PReLU weights
    w_vals = tl.load(w_ptr + offs, mask=mask, other=0.0)

    # Apply PReLU
    result = tl.where(x > 0, x, w_vals * x)

    # Normalize along channel dim (p=2)
    norm = tl.sqrt(tl.sum(result * result, axis=0))
    result = result / norm

    # Store
    tl.store(out_ptr + base_idx + offs * height * width, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        # Store the PReLU weight as a buffer
        self.register_buffer('prelu_weight', torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, num_channels, height, width = x.shape
        # Grid: one program per (batch, h, w) position
        total_positions = batch_size * height * width
        grid = (total_positions,)
        _prelu_normalize_kernel_v2[grid](
            x, self.prelu_weight, out,
            batch_size, num_channels, height, width,
            BLOCK_C=32,
        )
        return out
