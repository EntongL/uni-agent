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
    b = tl.program_id(0)
    out_h = in_h + pad_top + pad_bottom
    out_w = in_w + pad_left + pad_right

    h_tile = tl.program_id(1)
    w_tile = tl.program_id(2)

    h_start = h_tile * BLOCK_H
    w_start = w_tile * BLOCK_W

    h_idx = h_start + tl.arange(0, BLOCK_H)
    w_idx = w_start + tl.arange(0, BLOCK_W)

    h_mask = h_idx < out_h
    w_mask = w_idx < out_w

    h_in = h_idx - pad_top
    w_in = w_idx - pad_left

    h_in_mask = (h_in >= 0) & (h_in < in_h)
    w_in_mask = (w_in >= 0) & (w_in < in_w)

    # Use power-of-2 block for channels
    BLOCK_C: tl.constexpr = 4
    c = tl.arange(0, BLOCK_C)
    c_mask = c < num_channels

    # Load: shape (BLOCK_C, BLOCK_H, BLOCK_W)
    load_mask = c_mask[:, None, None] & h_in_mask[None, :, None] & w_in_mask[None, None, :]
    load_mask = load_mask & h_mask[None, :, None] & w_mask[None, None, :]

    idx = ((b * num_channels + c[:, None, None]) * in_h + h_in[None, :, None]) * in_w + w_in[None, None, :]
    vals = tl.load(x_ptr + idx, mask=load_mask, other=0.0)

    # For layernorm, we need to compute mean/var only over valid channels
    # Mask out invalid channels (set to 0 for sum, but track count)
    # Since num_channels is a runtime value, use c_mask to zero out invalid entries
    vals_masked = tl.where(c_mask[:, None, None], vals, 0.0)

    # mean over channel dim (only valid channels)
    mean = tl.sum(vals_masked, axis=0) / num_channels
    diff = vals_masked - mean[None, :, :]
    # Zero out invalid channels for var computation
    diff_masked = tl.where(c_mask[:, None, None], diff, 0.0)
    var = tl.sum(diff_masked * diff_masked, axis=0) / num_channels
    std = tl.sqrt(var + 1e-5)

    normalized = diff_masked / std[None, :, :]

    w = tl.load(weight_ptr + c, mask=c_mask, other=1.0)
    bias_val = tl.load(bias_ptr + c, mask=c_mask, other=0.0)

    result = normalized * w[:, None, None] + bias_val[:, None, None]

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

        weight = self.layer_norm.weight
        bias = self.layer_norm.bias

        BLOCK_H = 8
        BLOCK_W = 8

        grid = (batch_size,
                (out_h + BLOCK_H - 1) // BLOCK_H,
                (out_w + BLOCK_W - 1) // BLOCK_W)

        _zeropad_layernorm_kernel[grid](
            x, weight, bias, out,
            batch_size, in_h, in_w, channels,
            pad_left, pad_top, pad_right, pad_bottom,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
