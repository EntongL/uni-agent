import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr,
                        N, H, W,
                        pad_l, pad_r, pad_t, pad_b,
                        num_ch,
                        BLOCK: tl.constexpr):
    b = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)

    out_h = H + pad_t + pad_b
    out_w = W + pad_l + pad_r

    ih = oh - pad_t
    iw = ow - pad_l

    ch = tl.arange(0, BLOCK)
    mask_ch = ch < num_ch

    inside = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    # Load x[b, ch, ih, iw] with masking for both channel and spatial bounds
    x_val = tl.load(x_ptr + b * N * H * W + ch * H * W + ih * W + iw,
                    mask=mask_ch & inside, other=0.0)

    # Zero out invalid channel entries so they don't affect variance
    x_val = tl.where(mask_ch, x_val, 0.0)

    # LayerNorm over num_ch elements
    mean = tl.sum(x_val) / num_ch
    diff = x_val - mean
    # Zero out invalid channels before computing sum of squares
    diff = tl.where(mask_ch, diff, 0.0)
    var = tl.sum(diff * diff) / num_ch
    eps = 1e-5
    inv_std = 1.0 / tl.sqrt(var + eps)
    y = diff * inv_std

    w = tl.load(weight_ptr + ch, mask=mask_ch, other=1.0)
    bias = tl.load(bias_ptr + ch, mask=mask_ch, other=0.0)
    y = y * w + bias

    tl.store(out_ptr + b * N * out_h * out_w + ch * out_h * out_w + oh * out_w + ow,
             y, mask=mask_ch)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = padding
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        N, H, W = x.shape[1], x.shape[2], x.shape[3]
        pad_l, pad_r, pad_t, pad_b = self.padding
        out_h = H + pad_t + pad_b
        out_w = W + pad_l + pad_r
        out = torch.empty((x.shape[0], N, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK = 4
        grid = (x.shape[0], out_h, out_w)

        _zeropad_ln_kernel[grid](
            x, out,
            self.layer_norm.weight, self.layer_norm.bias,
            N, H, W,
            pad_l, pad_r, pad_t, pad_b,
            N,
            BLOCK=BLOCK,
        )
        return out
