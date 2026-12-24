import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_tanh_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    pad_width, pad_height,
    BLOCK: tl.constexpr,
):
    # Output spatial dims
    out_h = height + 2 * pad_height
    out_w = width + 2 * pad_width
    # Total output elements
    total = batch * channels * out_h * out_w

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    # Decompose linear index into (b, c, oh, ow)
    ow = offs % out_w
    tmp = offs // out_w
    oh = tmp % out_h
    tmp = tmp // out_h
    c = tmp % channels
    b = tmp // channels

    # Source coordinates
    sw = ow - pad_width
    sh = oh - pad_height

    in_mask = (sw >= 0) & (sw < width) & (sh >= 0) & (sh < height)

    # Source linear index
    src_idx = ((b * channels + c) * height + sh) * width + sw
    src_idx = tl.where(in_mask, src_idx, 0)

    val = tl.load(x_ptr + src_idx, mask=in_mask & mask, other=0.0)
    val = tl.math.tanh(val)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height

    def forward(self, x):
        batch, channels, height, width = x.shape
        out_h = height + 2 * self.pad_height
        out_w = width + 2 * self.pad_width
        out = torch.empty(
            (batch, channels, out_h, out_w), device=x.device, dtype=x.dtype
        )
        total = batch * channels * out_h * out_w
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _pad_tanh_kernel[grid](
            x, out,
            batch, channels, height, width,
            self.pad_width, self.pad_height,
            BLOCK=BLOCK,
        )
        return out
