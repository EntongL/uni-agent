import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_layernorm_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    # input shape: (N, C, H, W)
    N, C, H, W,
    # padding: (left, right, top, bottom)
    pad_left, pad_right, pad_top, pad_bottom,
    eps,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (n, c) slice
    n = tl.program_id(0)
    c = tl.program_id(1)

    # Output spatial dimensions
    out_h = H + pad_top + pad_bottom
    out_w = W + pad_left + pad_right

    # For LayerNorm, we normalize over the transposed dimension.
    # Reference: x -> padding -> transpose(1,-1) -> layernorm -> transpose(1,-1)
    # After padding: shape (N, C, out_h, out_w)
    # transpose(1, -1): shape (N, out_h, out_w, C)
    # LayerNorm over last dim (C channels)
    # So for each (n, h, w) position, we normalize across C channels.

    # We need to compute mean and variance across C for each (n, h, w)
    # Strategy: for each (n, h, w), load all C values, compute LN, store

    # Let's iterate over h and w positions
    # For each output position (oh, ow), the input value is:
    #   ih = oh - pad_top, iw = ow - pad_left
    #   if ih in [0, H) and iw in [0, W): x[n, c, ih, iw]
    #   else: 0

    # We process one (n, oh, ow) at a time, loading C values
    # Grid: (N, out_h * out_w) or we can do (N, C) and loop over spatial

    # Actually let's restructure: grid is (N * out_h * out_w,)
    # Each program handles one spatial output position for all channels

    # Reset: use program_id(0) for n, program_id(1) for spatial index
    spatial_idx = tl.program_id(1)
    oh = spatial_idx // out_w
    ow = spatial_idx % out_w

    # Input coordinates
    ih = oh - pad_top
    iw = ow - pad_left

    # Load all C channel values for this spatial position
    # c_idx ranges over [0, C)
    c_idx = tl.arange(0, 64)  # C=3, use power of 2
    mask_c = c_idx < C

    # Check if this output position maps to a valid input position
    valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    if valid:
        # x is (N, C, H, W), so x[n, c, ih, iw]
        # stride for c is H*W
        vals = tl.load(x_ptr + n * C * H * W + c_idx * H * W + ih * W + iw,
                       mask=mask_c, other=0.0)
    else:
        vals = tl.zeros((64,), dtype=tl.float32)

    # LayerNorm over C dimension
    mean = tl.sum(vals) / C
    diff = vals - mean
    var = tl.sum(diff * diff) / C
    inv_std = 1.0 / tl.sqrt(var + eps)
    normalized = diff * inv_std

    # Load weight and bias for LayerNorm
    w = tl.load(weight_ptr + c_idx, mask=mask_c, other=1.0)
    b = tl.load(bias_ptr + c_idx, mask=mask_c, other=0.0)
    result = normalized * w + b

    # Store to output: out[n, c, oh, ow]
    tl.store(out_ptr + n * C * out_h * out_w + c_idx * out_h * out_w + oh * out_w + ow,
             result, mask=mask_c)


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

        weight = self.layer_norm.weight
        bias = self.layer_norm.bias
        eps = self.layer_norm.eps

        grid = (N, out_h * out_w)
        _zeropad_layernorm_kernel[grid](
            x, out, weight, bias,
            N, C, H, W,
            pad_left, pad_right, pad_top, pad_bottom,
            eps,
            BLOCK_H=1,
            BLOCK_W=1,
            num_warps=1,
        )
        return out
