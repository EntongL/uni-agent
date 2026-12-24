import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_layernorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    in_h, in_w,
    pad_l, pad_r, pad_t, pad_b,
    BLK: tl.constexpr,
    IN_C: tl.constexpr,
):
    pid = tl.program_id(0)
    out_w = in_w + pad_l + pad_r
    out_h = in_h + pad_t + pad_b

    w_out = pid % out_w
    h_out = (pid // out_w) % out_h
    b = pid // (out_w * out_h)

    h_in = h_out - pad_t
    w_in = w_out - pad_l

    c_offsets = tl.arange(0, BLK)
    c_mask = c_offsets < IN_C

    if (h_in >= 0) & (h_in < in_h) & (w_in >= 0) & (w_in < in_w):
        x_vals = tl.load(x_ptr + (b * IN_C + c_offsets) * in_h * in_w + h_in * in_w + w_in,
                         mask=c_mask, other=0.0)
    else:
        x_vals = tl.zeros((BLK,), dtype=tl.float32)

    # Mask out invalid channels for computation
    x_masked = tl.where(c_mask, x_vals, 0.0)

    mean = tl.sum(x_masked) / IN_C
    diff = tl.where(c_mask, x_vals - mean, 0.0)
    var = tl.sum(diff * diff) / IN_C
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    y_vals = diff * rstd

    weight = tl.load(weight_ptr + c_offsets, mask=c_mask, other=1.0)
    bias = tl.load(bias_ptr + c_offsets, mask=c_mask, other=0.0)
    y_vals = y_vals * weight + bias

    tl.store(out_ptr + (b * IN_C + c_offsets) * out_h * out_w + h_out * out_w + w_out,
             y_vals, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.pad_values = padding
        self.num_channels = num_channels

    def forward(self, x):
        batch, in_c, in_h, in_w = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad_values
        out_h = in_h + pad_t + pad_b
        out_w = in_w + pad_l + pad_r

        out = torch.empty((batch, in_c, out_h, out_w), device=x.device, dtype=x.dtype)

        grid = (batch * out_h * out_w,)
        BLK = 4

        _zeropad_layernorm_kernel[grid](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            in_h, in_w,
            pad_l, pad_r, pad_t, pad_b,
            BLK=BLK, IN_C=in_c,
        )
        return out
