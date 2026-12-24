import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr,
                      batch, channels, height, width,
                      pad_t, pad_b, pad_l, pad_r,
                      BLOCK: tl.constexpr):
    # output shape: (batch, channels, height + pad_t + pad_b, width + pad_l + pad_r)
    out_h = height + pad_t + pad_b
    out_w = width + pad_l + pad_r
    # total output elements
    total = batch * channels * out_h * out_w
    # linear index over output tensor
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    # decompose linear index into (b, c, oh, ow)
    ow = idx % out_w
    idx2 = idx // out_w
    oh = idx2 % out_h
    idx3 = idx2 // out_h
    c = idx3 % channels
    b = idx3 // channels
    # source coordinates
    src_h = oh - pad_t
    src_w = ow - pad_l
    # valid if within source bounds
    valid = (src_h >= 0) & (src_h < height) & (src_w >= 0) & (src_w < width)
    # load from source (use 0 for out-of-bounds)
    src_idx = ((b * channels + c) * height + src_h) * width + src_w
    val = tl.load(x_ptr + src_idx, mask=mask & valid, other=0.0)
    # sign
    result = tl.sign(val)
    tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_t, pad_b, pad_l, pad_r = self.value
        batch, channels, height, width = x.shape
        out_h = height + pad_t + pad_b
        out_w = width + pad_l + pad_r
        out = torch.empty((batch, channels, out_h, out_w), dtype=x.dtype, device=x.device)
        total = batch * channels * out_h * out_w
        BLOCK = 4096
        grid = (triton.cdiv(total, BLOCK),)
        _pad_sign_kernel[grid](
            x, out,
            batch, channels, height, width,
            pad_t, pad_b, pad_l, pad_r,
            BLOCK=BLOCK,
        )
        return out
