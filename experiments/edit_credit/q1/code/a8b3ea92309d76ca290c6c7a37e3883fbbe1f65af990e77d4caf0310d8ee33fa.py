import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_layernorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, in_h, in_w, num_channels,
    pad_left, pad_top, pad_right, pad_bottom,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, channel) plane of the padded output.
    # Padded height = in_h + pad_top + pad_bottom
    # Padded width  = in_w + pad_left + pad_right
    # LayerNorm is applied along the channel dimension (num_channels) for each (h, w) position.
    #
    # Strategy: for each (b, h_padded, w_padded) position, we need values from all channels.
    # Since num_channels is small (3), we load all channels for a tile of (h, w) positions.

    b = tl.program_id(0)
    # We process the padded output spatially
    out_h = in_h + pad_top + pad_bottom
    out_w = in_w + pad_left + pad_right

    # Grid over spatial tiles: program_id(1) indexes h-tiles, program_id(2) indexes w-tiles
    h_tile = tl.program_id(1)
    w_tile = tl.program_id(2)

    h_start = h_tile * BLOCK_H
    w_start = w_tile * BLOCK_W

    # Load all channels for this tile of spatial positions
    # For each channel c, the input is at (b, c, h - pad_top, w - pad_left) if in bounds
    # We'll compute layernorm across channels for each spatial position

    # Load tile for each channel
    # h indices in padded space
    h_idx = h_start + tl.arange(0, BLOCK_H)
    w_idx = w_start + tl.arange(0, BLOCK_W)

    # Mask for padded output bounds
    h_mask = h_idx < out_h
    w_mask = w_idx < out_w

    # For each channel, load the corresponding input values
    # Input position: h_in = h_padded - pad_top, w_in = w_padded - pad_left
    h_in = h_idx - pad_top
    w_in = w_idx - pad_left

    # Bounds for input
    h_in_mask = (h_in >= 0) & (h_in < in_h)
    w_in_mask = (w_in >= 0) & (w_in < in_w)

    # Load values for all channels into a (num_channels, BLOCK_H, BLOCK_W) tensor
    # Since num_channels is small, we unroll
    c = tl.arange(0, 4)  # pad to power of 2
    c_mask = c < num_channels

    # 3D load: (channels, h, w)
    # input shape: (batch, channels, in_h, in_w)
    # for channel c, position (h_in, w_in): x_ptr[b, c, h_in, w_in]
    # flat index: ((b * num_channels + c) * in_h + h_in) * in_w + w_in

    # We need to be careful with bounds
    load_mask = c_mask[:, None, None] & h_in_mask[None, :, None] & w_in_mask[None, None, :]
    # Also need h_mask and w_mask for output bounds
    load_mask = load_mask & h_mask[None, :, None] & w_mask[None, None, :]

    # Compute flat indices
    # x_ptr is (batch, channels, in_h, in_w)
    idx = ((b * num_channels + c[:, None, None]) * in_h + h_in[None, :, None]) * in_w + w_in[None, None, :]
    vals = tl.load(x_ptr + idx, mask=load_mask, other=0.0)

    # Compute layernorm across channel dimension (axis 0)
    # mean and var across channels
    mean = tl.sum(vals, axis=0) / num_channels
    diff = vals - mean[None, :, :]
    var = tl.sum(diff * diff, axis=0) / num_channels
    std = tl.sqrt(var + 1e-5)  # default eps for LayerNorm

    # Normalize
    normalized = diff / std[None, :, :]

    # Apply weight and bias: weight[c], bias[c]
    w = tl.load(weight_ptr + c, mask=c_mask, other=1.0)
    bias = tl.load(bias_ptr + c, mask=c_mask, other=0.0)

    result = normalized * w[:, None, None] + bias[:, None, None]

    # Store to output: out_ptr has shape (batch, channels, out_h, out_w)
    # But wait - the reference does transpose(1, -1) before layernorm and back after.
    # Let me re-read the reference:
    # x = self.padding(x)  # (batch, channels, out_h, out_w)
    # x = x.transpose(1, -1)  # (batch, out_w, out_h, channels)
    # x = self.layer_norm(x)  # LayerNorm(num_channels) applied on last dim -> (batch, out_w, out_h, channels)
    # x = x.transpose(1, -1)  # (batch, channels, out_h, out_w)
    # So the output is (batch, channels, out_h, out_w)
    # And layernorm is applied along the channel dimension (last dim after transpose)
    # Which is the same as applying along dim 1 of the original (batch, channels, h, w)

    # Store: out_ptr[b, c, h_padded, w_padded]
    # flat: ((b * num_channels + c) * out_h + h_idx) * out_w + w_idx
    store_mask = c_mask[:, None, None] & h_mask[None, :, None] & w_mask[None, None, :]
    out_idx = ((b * num_channels + c[:, None, None]) * out_h + h_idx[None, :, None]) * out_w + w_idx[None, None, :]
    tl.store(out_ptr + out_idx, result, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = padding
        self.num_channels = num_channels

    def forward(self, x):
        batch_size, channels, in_h, in_w = x.shape
        pad_left, pad_top, pad_right, pad_bottom = self.padding
        out_h = in_h + pad_top + pad_bottom
        out_w = in_w + pad_left + pad_right

        out = torch.empty((batch_size, channels, out_h, out_w), device=x.device, dtype=x.dtype)

        # Get weight and bias from layer_norm
        weight = self.layer_norm.weight
        bias = self.layer_norm.bias

        BLOCK_H = 8
        BLOCK_W = 8

        grid = (batch_size,
                tl.cdiv(out_h, BLOCK_H),
                tl.cdiv(out_w, BLOCK_W))

        _zeropad_layernorm_kernel[grid](
            x, weight, bias, out,
            batch_size, in_h, in_w, channels,
            pad_left, pad_top, pad_right, pad_bottom,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
