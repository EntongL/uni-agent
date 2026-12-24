import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr,
                      batch, channels, height, width,
                      pad_top, pad_bottom, pad_left, pad_right,
                      BLOCK: tl.constexpr):
    # Output shape: (batch, channels, height + pad_top + pad_bottom,
    #                width + pad_left + pad_right)
    out_h = height + pad_top + pad_bottom
    out_w = width + pad_left + pad_right
    # Total output elements
    total = batch * channels * out_h * out_w
    # Each program handles a tile of BLOCK elements
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # Flatten index -> (b, c, oh, ow)
    ow = offs % out_w
    oh = (offs // out_w) % out_h
    c = (offs // (out_w * out_h)) % channels
    b = offs // (out_w * out_h * channels)
    # Source coords
    src_h = oh - pad_top
    src_w = ow - pad_left
    in_mask = mask & (src_h >= 0) & (src_h < height) & (src_w >= 0) & (src_w < width)
    # Source flat index
    src_idx = ((b * channels + c) * height + src_h) * width + src_w
    vals = tl.load(x_ptr + src_idx, mask=in_mask, other=0.0)
    # sign
    result = tl.where(vals > 0, 1.0, tl.where(vals < 0, -1.0, 0.0))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_top, pad_bottom, pad_left, pad_right = self.value
        batch, channels, height, width = x.shape
        out_h = height + pad_top + pad_bottom
        out_w = width + pad_left + pad_right
        out = torch.empty((batch, channels, out_h, out_w), device=x.device, dtype=x.dtype)
        total = batch * channels * out_h * out_w
        BLOCK = 4096
        grid = (256,)
        _pad_sign_kernel[grid](
            x, out,
            batch, channels, height, width,
            pad_top, pad_bottom, pad_left, pad_right,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
