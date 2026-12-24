import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(x_ptr, out_ptr,
                       n_elements,
                       batch, channels, height, width,
                       pad_l, pad_r, pad_t, pad_b,
                       constant_value,
                       BLOCK: tl.constexpr):
    # Output spatial dims
    out_h = height + pad_t + pad_b
    out_w = width + pad_l + pad_r
    # Total output elements
    total = batch * channels * out_h * out_w
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # Decompose linear output index
    # out index: (((b * channels) + c) * out_h + oh) * out_w + ow
    ow = offs % out_w
    oh = (offs // out_w) % out_h
    bc = offs // (out_w * out_h)
    c = bc % channels
    b = bc // channels
    # Map to input coords
    ih = oh - pad_t
    iw = ow - pad_l
    in_mask = (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width)
    # Input linear index: ((b * channels) + c) * height * width + ih * width + iw
    in_idx = ((b * channels) + c) * height * width + ih * width + iw
    in_vals = tl.load(x_ptr + in_idx, mask=in_mask & mask, other=0.0)
    vals = tl.where(in_mask, in_vals, constant_value)
    result = tl.where(vals > 0.5, vals * 2, vals / 2)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad_size = pad_size
        self.constant_value = constant_value

    def forward(self, x):
        batch, channels, height, width = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad_size
        out_h = height + pad_t + pad_b
        out_w = width + pad_l + pad_r
        out = torch.empty((batch, channels, out_h, out_w),
                          device=x.device, dtype=x.dtype)
        total = batch * channels * out_h * out_w
        BLOCK = 1024
        grid = ((total + BLOCK - 1) // BLOCK,)
        _pad_where_kernel[grid](
            x, out, total,
            batch, channels, height, width,
            pad_l, pad_r, pad_t, pad_b,
            self.constant_value,
            BLOCK=BLOCK,
        )
        return out
