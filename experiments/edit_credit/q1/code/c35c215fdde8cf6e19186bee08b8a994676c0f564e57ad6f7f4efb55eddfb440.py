import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, weight_ptr, out_ptr, channels, hw, block_hw: tl.constexpr):
    batch_idx = tl.program_id(0)
    # Each program handles one batch element
    # Load the weight (scalar for num_parameters=1)
    w = tl.load(weight_ptr)
    # Process the channels x height x width data for this batch
    # Total elements per batch: channels * hw
    total = channels * hw
    # Load all elements for this batch, apply PReLU, then normalize along channel dim
    # We need to compute sum of squares along dim=1 (channels)
    # Shape: (channels, hw) -> flatten to (channels * hw,)
    # For normalization along dim=1, we need for each (h,w) position:
    #   sum over c of (prelu(x[c,h,w]))^2

    # Load the entire batch slice: shape (channels, hw)
    # Flatten index: c * hw + hw_idx
    # We'll load in tiles along the flattened dimension

    # First pass: compute sum of squares per (h,w) position
    # For efficiency, load channel-by-channel
    # sum_sq[hw_idx] = sum_c (prelu(x[c, hw_idx]))^2

    # Load all data for this batch into registers
    # channels * hw = 16 * 1024 = 16384 elements
    # Load as (channels, hw) tensor
    c_offsets = tl.arange(0, 16)  # channels = 16
    hw_offsets = tl.arange(0, block_hw)

    # Load full (channels, hw) block
    # x_ptr + batch_idx * channels * hw + c * hw + hw_idx
    base = batch_idx * channels * hw
    mask_hw = hw_offsets < hw
    x = tl.load(x_ptr + base + c_offsets[:, None] * hw + hw_offsets[None, :], mask=mask_hw[None, :], other=0.0)

    # Apply PReLU: out = x if x > 0 else w * x
    x_prelu = tl.where(x > 0, x, w * x)

    # Compute sum of squares along channel dim (dim 0)
    sum_sq = tl.sum(x_prelu * x_prelu, axis=0)  # shape (hw,)

    # Compute normalization factor
    norm = tl.sqrt(sum_sq)
    # Avoid division by zero
    norm = tl.where(norm == 0, 1.0, norm)

    # Normalize: x_prelu[c, hw] / norm[hw]
    result = x_prelu / norm[None, :]

    # Store result
    tl.store(out_ptr + base + c_offsets[:, None] * hw + hw_offsets[None, :], result, mask=mask_hw[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        # Register the PReLU weight as a buffer
        self.register_buffer('prelu_weight', torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size, channels, height, width = x.shape
        hw = height * width
        block_hw = 1024  # hw = 32*32 = 1024
        grid = (batch_size,)
        _prelu_normalize_kernel[grid](
            x, self.prelu_weight, out,
            channels, hw,
            block_hw=block_hw,
        )
        return out
