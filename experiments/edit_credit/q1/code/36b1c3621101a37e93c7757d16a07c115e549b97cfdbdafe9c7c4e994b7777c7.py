import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_layernorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_channels, in_h, in_w,
    pad_l, pad_r, pad_t, pad_b,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one (batch, out_h, out_w) pixel.
    # LayerNorm is over the channel axis (num_channels) after transpose.
    b = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)

    # output spatial size
    out_h = in_h + pad_t + pad_b
    out_w = in_w + pad_l + pad_r

    # input coords (before padding)
    ih = oh - pad_t
    iw = ow - pad_l

    # load channels: zero if outside input bounds
    c = tl.arange(0, BLOCK_C)
    c_mask = c < num_channels
    # valid if ih in [0, in_h) and iw in [0, in_w)
    valid = (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
    # x layout: (batch, channel, h, w)
    # index: b * num_channels * in_h * in_w + c * in_h * in_w + ih * in_w + iw
    x_val = tl.load(
        x_ptr + b * num_channels * in_h * in_w
        + c * in_h * in_w + ih * in_w + iw,
        mask=c_mask & valid, other=0.0,
    )

    # LayerNorm over channels
    mean = tl.sum(x_val) / num_channels
    diff = x_val - mean
    var = tl.sum(diff * diff) / num_channels
    # eps default 1e-5
    inv_std = 1.0 / tl.sqrt(var + 1e-5)
    y = diff * inv_std

    # load weight and bias
    w = tl.load(weight_ptr + c, mask=c_mask, other=1.0)
    bias = tl.load(bias_ptr + c, mask=c_mask, other=0.0)
    y = y * w + bias

    # store to output: (batch, channel, out_h, out_w)
    tl.store(
        out_ptr + b * num_channels * out_h * out_w
        + c * out_h * out_w + oh * out_w + ow,
        y, mask=c_mask,
    )


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = padding
        # padding is (pad_l, pad_r, pad_t, pad_b) for ZeroPad2d
        self.pad_l = padding[0]
        self.pad_r = padding[1]
        self.pad_t = padding[2]
        self.pad_b = padding[3]
        self.num_channels = num_channels

    def forward(self, x):
        b, c, h, w = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad_l, self.pad_r, self.pad_t, self.pad_b
        out_h = h + pad_t + pad_b
        out_w = w + pad_l + pad_r
        out = torch.empty((b, c, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_C = 4  # next power of 2 >= num_channels
        grid = (b, out_h, out_w)
        _zeropad_layernorm_kernel[grid](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            c, h, w,
            pad_l, pad_r, pad_t, pad_b,
            BLOCK_C=BLOCK_C,
        )
        return out
