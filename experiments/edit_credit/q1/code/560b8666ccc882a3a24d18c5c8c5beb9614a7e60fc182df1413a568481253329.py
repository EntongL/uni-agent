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
):
    # Grid: (N * out_h * out_w,)
    # Each program handles one spatial output position for one batch element
    pid = tl.program_id(0)

    out_h = in_h + pad_top + pad_bottom
    out_w = in_w + pad_left + pad_right
    total_spatial = out_h * out_w

    n = pid // total_spatial
    spatial_pos = pid % total_spatial
    h_idx = spatial_pos // out_w
    w_idx = spatial_pos % out_w

    # Input coordinates
    in_h_idx = h_idx - pad_top
    in_w_idx = w_idx - pad_left
    in_bounds = (in_h_idx >= 0) & (in_h_idx < in_h) & \
                (in_w_idx >= 0) & (in_w_idx < in_w)

    # Load all channel values for this spatial position
    # x layout: (N, C, H, W)
    # x[n, c, h, w] is at: n * C * H * W + c * H * W + h * W + w
    c_idx = tl.arange(0, 4)
    c_mask = c_idx < num_channels

    # Compute offsets for loading: (4,)
    offsets = n * num_channels * in_h * in_w + c_idx * in_h * in_w
    # Add spatial offset if in bounds
    spatial_offset = in_h_idx * in_w + in_w_idx

    # Load channel values
    vals = tl.load(x_ptr + offsets + spatial_offset,
                   mask=c_mask & in_bounds,
                   other=0.0)

    # LayerNorm over channels
    mean = tl.sum(vals) / num_channels
    centered = vals - mean
    var = tl.sum(centered * centered) / num_channels
    std = tl.sqrt(var + eps)
    normalized = centered / std

    # Apply affine transformation
    w_vals = tl.load(weight_ptr + c_idx, mask=c_mask, other=1.0)
    b_vals = tl.load(bias_ptr + c_idx, mask=c_mask, other=0.0)
    result = normalized * w_vals + b_vals

    # Store to output
    # out layout: (N, C, out_h, out_w)
    # out[n, c, h, w] is at: n * C * out_h * out_w + c * out_h * out_w + h * out_w + w
    out_offsets = n * num_channels * out_h * out_w + c_idx * out_h * out_w + h_idx * out_w + w_idx
    tl.store(out_ptr + out_offsets, result, mask=c_mask)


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

        total = N * out_h * out_w
        grid = (total,)

        _zeropad_layernorm_kernel[grid](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            C, H, W,
            pad_left, pad_top, pad_right, pad_bottom,
            self.layer_norm.eps,
        )
        return out
