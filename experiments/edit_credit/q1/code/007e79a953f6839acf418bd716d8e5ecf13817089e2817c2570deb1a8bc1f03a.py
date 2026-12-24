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
    # Each program handles one (batch, channel) slice.
    # Layout: input x is (N, C, H, W), output is (N, C, H+pt+pb, W+pl+pr)
    # LayerNorm is applied along the (H_padded, W_padded) dimension after transpose.
    # Actually, let's re-read the reference:
    # x = padding(x)  -> (N, C, H+pt+pb, W+pl+pr)
    # x = x.transpose(1, -1)  -> (N, W+pl+pr, H+pt+pb, C)
    # x = layer_norm(x)  # LayerNorm over last dim (C)
    # x = x.transpose(1, -1)  -> (N, C, H+pt+pb, W+pl+pr)
    # So LayerNorm is over the C dimension (num_channels=3).
    # This means for each (n, h, w) position, we normalize across channels.

    n = tl.program_id(0)
    # We process the output spatial dimensions
    out_h = in_h + pad_top + pad_bottom
    out_w = in_w + pad_left + pad_right

    # For each output position (h, w), load the C values across channels and normalize
    # Grid: (N, out_h * out_w / BLOCK_HW)
    spatial_id = tl.program_id(1)
    hw_start = spatial_id * BLOCK_HW

    # We need to load for each channel c, the value at (n, c, h, w)
    # But the padding means: for output (h, w), the input is at (h - pad_top, w - pad_left)
    # if in bounds, else 0.

    # Process BLOCK_HW spatial positions at a time
    for hw_offset in range(0, out_h * out_w, BLOCK_HW):
        hw_idx = hw_start + hw_offset + tl.arange(0, BLOCK_HW)
        mask = hw_idx < out_h * out_w
        h_idx = hw_idx // out_w
        w_idx = hw_idx % out_w

        # Input coordinates
        in_h_idx = h_idx - pad_top
        in_w_idx = w_idx - pad_left

        # Bounds check for input
        in_bounds = (in_h_idx >= 0) & (in_h_idx < in_h) & \
                    (in_w_idx >= 0) & (in_w_idx < in_w) & mask

        # Load values for all channels: shape (num_channels, BLOCK_HW)
        # x is (N, C, H, W) so x[n, c, h, w] is at offset n*C*H*W + c*H*W + h*W + w
        c_idx = tl.arange(0, 32)  # power of 2 >= num_channels
        c_mask = c_idx < num_channels

        # Compute input pointer offsets: (C, BLOCK_HW)
        # x[n, c, in_h, in_w] = x_ptr + n*C*H*W + c*H*W + in_h*W + in_w
        offsets = (c_idx[:, None] * in_h * in_w +
                   in_h_idx[None, :] * in_w + in_w_idx[None, :])
        # Full offset with batch
        full_offsets = n * num_channels * in_h * in_w + offsets

        # Load with masking: out of bounds -> 0
        loaded = tl.load(x_ptr + full_offsets,
                         mask=c_mask[:, None] & in_bounds[None, :],
                         other=0.0)

        # LayerNorm over channel dimension (axis=0)
        mean = tl.sum(loaded, axis=0) / num_channels
        centered = loaded - mean[None, :]
        var = tl.sum(centered * centered, axis=0) / num_channels
        std = tl.sqrt(var + eps)
        normalized = centered / std[None, :]

        # Apply weight and bias: weight/bias are (C,)
        w_vals = tl.load(weight_ptr + c_idx, mask=c_mask, other=1.0)
        b_vals = tl.load(bias_ptr + c_idx, mask=c_mask, other=0.0)
        result = normalized * w_vals[:, None] + b_vals[:, None]

        # Store to output: out(n, c, h, w) at offset n*C*OutH*OutW + c*OutH*OutW + h*OutW + w
        out_offsets = (c_idx[:, None] * out_h * out_w +
                       h_idx[None, :] * out_w + w_idx[None, :])
        tl.store(out_ptr + n * num_channels * out_h * out_w + out_offsets,
                 result, mask=c_mask[:, None] & mask[None, :])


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

        BLOCK_HW = 64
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
