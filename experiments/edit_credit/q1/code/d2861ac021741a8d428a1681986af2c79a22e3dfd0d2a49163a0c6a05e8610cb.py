import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_layernorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    in_h, in_w, num_channels,
    pad_left, pad_right, pad_top, pad_bottom,
    out_h, out_w,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles a block of flat output positions for one batch element
    # Output shape: (batch, channels, out_h, out_w)
    # We process flat indices in the (channels, out_h, out_w) space

    b = tl.program_id(0)
    block_id = tl.program_id(1)

    # Total output elements per batch: channels * out_h * out_w
    total_per_batch = num_channels * out_h * out_w

    # Flat index range for this block
    flat_start = block_id * BLOCK_SIZE
    flat_idx = flat_start + tl.arange(0, BLOCK_SIZE)
    flat_mask = flat_idx < total_per_batch

    # Decompose flat index into (c, h, w)
    # flat = c * out_h * out_w + h * out_w + w
    cw = out_h * out_w
    c = flat_idx // cw
    hw = flat_idx % cw
    h = hw // out_w
    w = hw % out_w

    # Input position
    h_in = h - pad_top
    w_in = w - pad_left

    # Bounds check for input
    in_bounds = (h_in >= 0) & (h_in < in_h) & (w_in >= 0) & (w_in < in_w)

    # For layernorm across channels, we need all channel values at each (h, w)
    # Since num_channels is small (3), load all channels for each spatial position
    # But we're processing flat indices, so we need a different approach

    # Alternative: process spatial positions, load all channels
    # Let's restructure: each program handles a block of spatial (h, w) positions
    # and loads all channels for each

    # Actually, let's use a simpler approach:
    # Process the output in (h, w) tiles, loading all channels at once

    # Reset: use 2D tiling over spatial dimensions
    # program_id(1) indexes into a 1D grid of spatial tiles
    spatial_total = out_h * out_w
    # We'll use a 1D block over spatial positions

    # Actually let me just do a simple elementwise approach with a different strategy:
    # For each output element (b, c, h, w), we need the mean and std across c for fixed (b, h, w)
    # So we need to load all 3 channels for each (h, w) position

    # Let's process BLOCK_SIZE spatial positions at a time
    # For each spatial position, load num_channels values, compute LN, store

    # Spatial flat index
    spatial_idx = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    spatial_mask = spatial_idx < spatial_total

    # Decompose to (h, w) in padded space
    h_p = spatial_idx // out_w
    w_p = spatial_idx % out_w

    # Input coordinates
    h_in_p = h_p - pad_top
    w_in_p = w_p - pad_left
    in_bounds_p = (h_in_p >= 0) & (h_in_p < in_h) & (w_in_p >= 0) & (w_in_p < in_w)

    # Load all channels: shape (BLOCK_SIZE, num_channels_padded)
    # For spatial position i, channel c: x[b, c, h_in_p[i], w_in_p[i]]
    # flat: (b * num_channels + c) * in_h * in_w + h_in_p[i] * in_w + w_in_p[i]
    BLOCK_C: tl.constexpr = 4
    cc = tl.arange(0, BLOCK_C)
    c_mask = cc < num_channels

    # Load: (BLOCK_SIZE, BLOCK_C)
    load_idx = ((b * num_channels + cc[None, :]) * in_h + h_in_p[:, None]) * in_w + w_in_p[:, None]
    load_mask = spatial_mask[:, None] & c_mask[None, :] & in_bounds_p[:, None]
    vals = tl.load(x_ptr + load_idx, mask=load_mask, other=0.0)

    # Mask invalid channels
    vals_m = tl.where(c_mask[None, :], vals, 0.0)

    # Layernorm across channel dim (axis=1)
    mean = tl.sum(vals_m, axis=1) / num_channels
    diff = vals_m - mean[:, None]
    diff_m = tl.where(c_mask[None, :], diff, 0.0)
    var = tl.sum(diff_m * diff_m, axis=1) / num_channels
    std = tl.sqrt(var + 1e-5)
    normalized = diff_m / std[:, None]

    # Apply affine
    w_affine = tl.load(weight_ptr + cc, mask=c_mask, other=1.0)
    b_affine = tl.load(bias_ptr + cc, mask=c_mask, other=0.0)
    result = normalized * w_affine[None, :] + b_affine[None, :]

    # Store: out[b, c, h_p, w_p]
    # flat: (b * num_channels + c) * out_h * out_w + h_p * out_w + w_p
    store_idx = ((b * num_channels + cc[None, :]) * out_h + h_p[:, None]) * out_w + w_p[:, None]
    store_mask = spatial_mask[:, None] & c_mask[None, :]
    tl.store(out_ptr + store_idx, result, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = padding
        self.num_channels = num_channels

    def forward(self, x):
        batch_size, channels, in_h, in_w = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.padding
        out_h = in_h + pad_top + pad_bottom
        out_w = in_w + pad_left + pad_right

        out = torch.empty((batch_size, channels, out_h, out_w), device=x.device, dtype=x.dtype)

        weight = self.layer_norm.weight
        bias = self.layer_norm.bias

        BLOCK_SIZE = 256
        spatial_total = out_h * out_w
        num_blocks = (spatial_total + BLOCK_SIZE - 1) // BLOCK_SIZE

        grid = (batch_size, num_blocks)

        _zeropad_layernorm_kernel[grid](
            x, weight, bias, out,
            in_h, in_w, channels,
            pad_left, pad_right, pad_top, pad_bottom,
            out_h, out_w,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
