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
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    h_tile = tl.program_id(1)
    w_tile = tl.program_id(2)

    h_start = h_tile * BLOCK_H
    w_start = w_tile * BLOCK_W

    h_p = h_start + tl.arange(0, BLOCK_H)
    w_p = w_start + tl.arange(0, BLOCK_W)

    h_mask = h_p < out_h
    w_mask = w_p < out_w

    h_in = h_p - pad_top
    w_in = w_p - pad_left
    h_in_mask = (h_in >= 0) & (h_in < in_h)
    w_in_mask = (w_in >= 0) & (w_in < in_w)

    # Load all 3 channels for this (BLOCK_H, BLOCK_W) tile
    idx0 = (b * num_channels + 0) * in_h * in_w + h_in[:, None] * in_w + w_in[None, :]
    mask0 = h_in_mask[:, None] & w_in_mask[None, :]
    v0 = tl.load(x_ptr + idx0, mask=mask0, other=0.0)

    idx1 = (b * num_channels + 1) * in_h * in_w + h_in[:, None] * in_w + w_in[None, :]
    v1 = tl.load(x_ptr + idx1, mask=mask0, other=0.0)

    idx2 = (b * num_channels + 2) * in_h * in_w + h_in[:, None] * in_w + w_in[None, :]
    v2 = tl.load(x_ptr + idx2, mask=mask0, other=0.0)

    # Layernorm across 3 channels
    mean = (v0 + v1 + v2) / 3.0
    d0 = v0 - mean
    d1 = v1 - mean
    d2 = v2 - mean
    var = (d0 * d0 + d1 * d1 + d2 * d2) / 3.0
    std = tl.sqrt(var + 1e-5)
    rstd = 1.0 / std

    w0 = tl.load(weight_ptr + 0)
    w1 = tl.load(weight_ptr + 1)
    w2 = tl.load(weight_ptr + 2)
    b0 = tl.load(bias_ptr + 0)
    b1 = tl.load(bias_ptr + 1)
    b2 = tl.load(bias_ptr + 2)

    o0 = d0 * rstd * w0 + b0
    o1 = d1 * rstd * w1 + b1
    o2 = d2 * rstd * w2 + b2

    store_mask = h_mask[:, None] & w_mask[None, :]
    out_base = b * 3 * out_h * out_w
    sh = h_p[:, None] * out_w
    sw = w_p[None, :]

    tl.store(out_ptr + out_base + 0 * out_h * out_w + sh + sw, o0, mask=store_mask)
    tl.store(out_ptr + out_base + 1 * out_h * out_w + sh + sw, o1, mask=store_mask)
    tl.store(out_ptr + out_base + 2 * out_h * out_w + sh + sw, o2, mask=store_mask)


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

        BLOCK_H = 8
        BLOCK_W = 8

        grid = (batch_size,
                (out_h + BLOCK_H - 1) // BLOCK_H,
                (out_w + BLOCK_W - 1) // BLOCK_W)

        _zeropad_layernorm_kernel[grid](
            x, weight, bias, out,
            in_h, in_w, channels,
            pad_left, pad_right, pad_top, pad_bottom,
            out_h, out_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
