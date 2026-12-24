import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad_kernel(
    x_ptr, out_ptr, MIN_VAL, MAX_VAL, PAD_VAL,
    IN_H, IN_W, OUT_H, OUT_W,
    PAD_TOP, PAD_LEFT, PAD_BOTTOM, PAD_RIGHT,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    plane_size_in = IN_H * IN_W
    plane_size_out = OUT_H * OUT_W
    x_plane_ptr = x_ptr + pid * plane_size_in
    out_plane_ptr = out_ptr + pid * plane_size_out
    for oh in range(0, OUT_H, BLOCK_H):
        for ow in range(0, OUT_W, BLOCK_W):
            h_off = oh + tl.arange(0, BLOCK_H)
            w_off = ow + tl.arange(0, BLOCK_W)
            h_mask = h_off < OUT_H
            w_mask = w_off < OUT_W
            mask = h_mask[:, None] & w_mask[None, :]
            src_h = h_off - PAD_TOP
            src_w = w_off - PAD_LEFT
            src_h_mask = (src_h >= 0) & (src_h < IN_H)
            src_w_mask = (src_w >= 0) & (src_w < IN_W)
            src_mask = src_h_mask[:, None] & src_w_mask[None, :]
            valid = mask & src_mask
            ptr = x_plane_ptr + src_h[:, None] * IN_W + src_w[None, :]
            vals = tl.load(ptr, mask=valid, other=0.0)
            vals = tl.clamp(vals, MIN_VAL, MAX_VAL)
            result = tl.where(valid, vals, PAD_VAL)
            out_off = h_off[:, None] * OUT_W + w_off[None, :]
            tl.store(out_plane_ptr + out_off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_size
        out_h = H + pad_top + pad_bottom
        out_w = W + pad_left + pad_right
        out = torch.empty((B, C, out_h, out_w), dtype=x.dtype, device=x.device)
        total_planes = B * C
        grid = (total_planes,)
        _clamp_pad_kernel[grid](
            x, out, self.min_val, self.max_val, self.padding_value,
            H, W, out_h, out_w,
            pad_top, pad_left, pad_bottom, pad_right,
            BLOCK_H=32, BLOCK_W=32,
        )
        return out
