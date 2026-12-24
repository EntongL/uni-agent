import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_layernorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_channels, in_h, in_w,
    pad_left, pad_top, pad_right, pad_bottom,
    eps,
    BLOCK_HW: tl.constexpr,
):
    n = tl.program_id(0)
    spatial_id = tl.program_id(1)

    out_h = in_h + pad_top + pad_bottom
    out_w = in_w + pad_left + pad_right
    total_spatial = out_h * out_w

    hw_start = spatial_id * BLOCK_HW
    hw_idx = hw_start + tl.arange(0, BLOCK_HW)
    hw_mask = hw_idx < total_spatial

    h_idx = hw_idx // out_w
    w_idx = hw_idx % out_w

    # Input coordinates (accounting for padding)
    in_h_idx = h_idx - pad_top
    in_w_idx = w_idx - pad_left

    # Bounds check for input
    in_bounds = (in_h_idx >= 0) & (in_h_idx < in_h) & \
                (in_w_idx >= 0) & (in_w_idx < in_w) & hw_mask

    # For each spatial position, load all channel values and compute LayerNorm
    # Channel dimension is small (3), so we loop over channels
    # x layout: (N, C, H, W), stride: C*H*W, H*W, W, 1

    # Load all channels for this batch and spatial positions
    # We'll use a small loop since num_channels is small
    # First, compute the base offset for this batch
    batch_base = n * num_channels * in_h * in_w

    # For LayerNorm over channels: for each spatial pos, compute mean/var over C values
    # Since C=3 is small, load all C values for each spatial position

    # Approach: load a (C, BLOCK_HW) tile
    # Use a fixed size that's power of 2 and >= num_channels
    C_BLOCK: tl.constexpr = 4

    c_idx = tl.arange(0, C_BLOCK)
    c_mask = c_idx < num_channels

    # offsets shape: (C_BLOCK, BLOCK_HW)
    # x[n, c, h, w] is at: batch_base + c * in_h * in_w + h * in_w + w
    spatial_offsets = in_h_idx * in_w + in_w_idx  # (BLOCK_HW,)
    channel_offsets = c_idx * in_h * in_w  # (C_BLOCK,)

    # Full 2D offsets: (C_BLOCK, BLOCK_HW)
    full_offsets = batch_base + channel_offsets[:, None] + spatial_offsets[None, :]

    # Load: (C_BLOCK, BLOCK_HW)
    loaded = tl.load(x_ptr + full_offsets,
                     mask=c_mask[:, None] & in_bounds[None, :],
                     other=0.0)

    # LayerNorm over channel axis (axis=0)
    # Mean over channels: (BLOCK_HW,)
    mean = tl.sum(loaded, axis=0) / num_channels
    centered = loaded - mean[None, :]
    var = tl.sum(centered * centered, axis=0) / num_channels
    std = tl.sqrt(var + eps)
    normalized = centered / std[None, :]

    # Load weight and bias: (C_BLOCK,)
    w_vals = tl.load(weight_ptr + c_idx, mask=c_mask, other=1.0)
    b_vals = tl.load(bias_ptr + c_idx, mask=c_mask, other=0.0)

    result = normalized * w_vals[:, None] + b_vals[:, None]

    # Store to output
    # out layout: (N, C, out_h, out_w)
    out_batch_base = n * num_channels * out_h * out_w
    out_spatial_offsets = h_idx * out_w + w_idx  # (BLOCK_HW,)
    out_channel_offsets = c_idx * out_h * out_w  # (C_BLOCK,)
    out_full_offsets = out_batch_base + out_channel_offsets[:, None] + out_spatial_offsets[None, :]

    tl.store(out_ptr + out_full_offsets,
             result, mask=c_mask[:, None] & hw_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = padding
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.padding
        out_h = H + pad_top + pad_bottom
        out_w = W + pad_left + pad_right
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_HW = 32
        spatial_blocks = (out_h * out_w + BLOCK_HW - 1) // BLOCK_HW
        grid = (N, spatial_blocks)

        _zeropad_layernorm_kernel[grid](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            C, H, W,
            pad_left, pad_top, pad_right, pad_bottom,
            self.layer_norm.eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
