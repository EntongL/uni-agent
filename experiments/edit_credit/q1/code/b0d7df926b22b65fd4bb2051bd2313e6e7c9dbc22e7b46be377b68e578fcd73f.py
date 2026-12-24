import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    min_val, max_val, pad_value,
    BLOCK: tl.constexpr,
):
    # Linear index over the output tensor
    total = out_h * out_w
    for i in range(0, total, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        oh = idx // out_w
        ow = idx % out_w
        in_hi = oh - tl.program_id(1) // in_h  # wrong, need proper indexing
        pass


@triton.jit
def _clamp_pad2d(
    x_ptr, out_ptr,
    batch, channels, in_h, in_w,
    pad_left, pad_top, pad_right, pad_bottom,
    min_val, max_val, pad_value,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # grid: (batch * channels,)
    bc = tl.program_id(0)
    b = bc // channels
    c = bc % channels
    out_h = in_h + pad_top + pad_bottom
    out_w = in_w + pad_left + pad_right
    x_base = (b * channels + c) * in_h * in_w
    out_base = (b * channels + c) * out_h * out_w
    # fill top padding rows
    for oh in range(0, pad_top, BLOCK_H):
        oh_i = oh + tl.arange(0, BLOCK_H)
        for ow in range(0, out_w, BLOCK_W):
            ow_i = ow + tl.arange(0, BLOCK_W)
            mask = (oh_i < pad_top) & (ow_i < out_w)
            tl.store(out_ptr + out_base + oh_i * out_w + ow_i, pad_value, mask=mask)
    # fill middle rows (inner + left/right padding)
    for oh in range(pad_top, out_h - pad_bottom, BLOCK_H):
        oh_i = oh + tl.arange(0, BLOCK_H)
        in_hi = oh_i - pad_top
        for ow in range(0, out_w, BLOCK_W):
            ow_i = ow + tl.arange(0, BLOCK_W)
            in_wi = ow_i - pad_left
            inner_mask = (in_hi >= 0) & (in_hi < in_h) & (in_wi >= 0) & (in_wi < in_w)
            vals = tl.load(x_ptr + x_base + in_hi * in_w + in_wi, mask=inner_mask, other=0.0)
            vals = tl.minimum(tl.maximum(vals, min_val), max_val)
            result = tl.where(inner_mask, vals, pad_value)
            tl.store(out_ptr + out_base + oh_i * out_w + ow_i, result,
                     mask=(oh_i < out_h) & (ow_i < out_w))
    # fill bottom padding rows
    for oh in range(out_h - pad_bottom, out_h, BLOCK_H):
        oh_i = oh + tl.arange(0, BLOCK_H)
        for ow in range(0, out_w, BLOCK_W):
            ow_i = ow + tl.arange(0, BLOCK_W)
            mask = (oh_i < out_h) & (ow_i < out_w)
            tl.store(out_ptr + out_base + oh_i * out_w + ow_i, pad_value, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        batch, channels, in_h, in_w = x.shape
        pl, pt, pr, pb = self.pad_size
        out_h = in_h + pt + pb
        out_w = in_w + pl + pr
        out = torch.empty((batch, channels, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (batch * channels,)
        BLOCK_H = 8
        BLOCK_W = 64
        _clamp_pad2d[grid](x, out, batch, channels, in_h, in_w,
                           pl, pt, pr, pb,
                           self.min_val, self.max_val, self.padding_value,
                           BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
