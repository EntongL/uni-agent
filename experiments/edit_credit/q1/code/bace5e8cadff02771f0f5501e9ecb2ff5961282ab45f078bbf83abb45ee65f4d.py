import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_layernorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch, in_c, in_h, in_w,
    pad_l, pad_r, pad_t, pad_b,
    BLK: tl.constexpr,
):
    # out shape: (batch, out_c, out_h, out_w)
    # out_c = in_c (padding is on spatial dims for ZeroPad2d (l,r,t,b))
    # Actually ZeroPad2d(padding) with padding=(1,2,1,2) means (left, right, top, bottom)
    # Input: (batch, channels, height, width)
    # After pad: (batch, channels, height+top+bottom, width+left+right)
    # Then transpose(1, -1): (batch, width+left+right, height+top+bottom, channels)
    # LayerNorm over last dim (channels)
    # Then transpose back: (batch, channels, height+top+bottom, width+left+right)

    # So effectively: zero-pad spatially, then layernorm over channels dim
    # out[b, c, h, w] = layernorm over c of padded[b, :, h, w]

    # Grid: (batch * out_h * out_w,)
    # Each program handles one (b, h, w) position, computing LN over channels

    pid = tl.program_id(0)
    out_w = in_w + pad_l + pad_r
    out_h = in_h + pad_t + pad_b

    # pid maps to (b, h_out, w_out)
    w_out = pid % out_w
    h_out = (pid // out_w) % out_h
    b = pid // (out_w * out_h)

    # Load the channel values at this spatial position
    # padded[b, c, h_out, w_out] = x[b, c, h_out - pad_t, w_out - pad_l]
    # if in bounds, else 0
    h_in = h_out - pad_t
    w_in = w_out - pad_l

    # Load all channels (num_channels is small, e.g. 3)
    # Use a block to load channels
    c_offsets = tl.arange(0, BLK)
    # Mask for valid channels
    c_mask = c_offsets < in_c

    if (h_in >= 0) & (h_in < in_h) & (w_in >= 0) & (w_in < in_w):
        # Load from input: x[b, c, h_in, w_in]
        # x is (batch, in_c, in_h, in_w)
        x_vals = tl.load(x_ptr + (b * in_c + c_offsets) * in_h * in_w + h_in * in_w + w_in,
                         mask=c_mask, other=0.0)
    else:
        x_vals = tl.zeros((BLK,), dtype=tl.float32)

    # LayerNorm over channels
    mean = tl.sum(x_vals) / in_c
    diff = x_vals - mean
    var = tl.sum(diff * diff) / in_c
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    y_vals = diff * rstd

    # Apply weight and bias
    weight = tl.load(weight_ptr + c_offsets, mask=c_mask, other=1.0)
    bias = tl.load(bias_ptr + c_offsets, mask=c_mask, other=0.0)
    y_vals = y_vals * weight + bias

    # Store to output: out[b, c, h_out, w_out]
    # out is (batch, in_c, out_h, out_w)
    tl.store(out_ptr + (b * in_c + c_offsets) * out_h * out_w + h_out * out_w + w_out,
             y_vals, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.num_channels = num_channels
        self.padding = padding

    def forward(self, x):
        batch, in_c, in_h, in_w = x.shape
        pad_l, pad_r, pad_t, pad_b = self.padding
        out_h = in_h + pad_t + pad_b
        out_w = in_w + pad_l + pad_r

        out = torch.empty((batch, in_c, out_h, out_w), device=x.device, dtype=x.dtype)

        # Grid: one program per (b, h_out, w_out)
        grid = (batch * out_h * out_w,)
        BLK = 4  # power of 2 >= num_channels

        _zeropad_layernorm_kernel[grid](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            batch, in_c, in_h, in_w,
            pad_l, pad_r, pad_t, pad_b,
            BLK=BLK,
        )
        return out
