import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr,
                      in_c, in_h, in_w,
                      pad_top, pad_bottom, pad_left, pad_right,
                      out_h, out_w,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # pid maps to (batch, channel) pair
    # x layout: (batch, in_c, in_h, in_w)
    # out layout: (batch, in_c, out_h, out_w)

    # Base offset for this (b, c) in x: pid * in_h * in_w
    # Base offset for this (b, c) in out: pid * out_h * out_w
    x_base = pid * in_h * in_w
    out_base = pid * out_h * out_w

    for oh_start in range(0, out_h, BLOCK):
        oh = oh_start + tl.arange(0, BLOCK)
        oh_mask = oh < out_h
        ih = oh - pad_top
        ih_valid = (ih >= 0) & (ih < in_h) & oh_mask
        ih_safe = tl.where(ih_valid, ih, 0)

        for ow_start in range(0, out_w, BLOCK):
            ow = ow_start + tl.arange(0, BLOCK)
            ow_mask = ow < out_w
            iw = ow - pad_left
            iw_valid = (iw >= 0) & (iw < in_w) & ow_mask
            iw_safe = tl.where(iw_valid, iw, 0)

            mask_2d = ih_valid[:, None] & iw_valid[None, :]

            idx = ih_safe[:, None] * in_w + iw_safe[None, :]
            vals = tl.load(x_ptr + x_base + idx, mask=mask_2d, other=0.0)

            result = tl.sign(vals)

            out_idx = oh[:, None] * out_w + ow[None, :]
            out_mask_2d = oh_mask[:, None] & ow_mask[None, :]
            tl.store(out_ptr + out_base + out_idx, result, mask=out_mask_2d)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_top, pad_bottom, pad_left, pad_right = self.value
        batch, channels, in_h, in_w = x.shape
        out_h = in_h + pad_top + pad_bottom
        out_w = in_w + pad_left + pad_right

        out = torch.empty((batch, channels, out_h, out_w), device=x.device, dtype=x.dtype)

        grid = (batch * channels,)

        _pad_sign_kernel[grid](
            x, out,
            channels, in_h, in_w,
            pad_top, pad_bottom, pad_left, pad_right,
            out_h, out_w,
            BLOCK=16,
        )

        return out
