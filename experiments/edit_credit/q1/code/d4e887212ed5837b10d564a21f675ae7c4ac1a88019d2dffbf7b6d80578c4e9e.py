import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(
    x_ptr, out_ptr,
    batch, in_h, in_w,
    out_h, out_w,
    pad_left, pad_right, pad_top, pad_bottom,
    channels,
    BLOCK: tl.constexpr,
):
    num_prog = tl.num_programs(0)
    total = batch * out_h * out_w * channels
    for base in range(0, total, BLOCK * num_prog):
        idx = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        # idx layout: [batch, channel, h, w]
        w = idx % out_w
        h = (idx // out_w) % out_h
        bc = idx // (out_w * out_h)
        c = bc % channels
        b = bc // channels
        in_w_coord = w - pad_left
        in_h_coord = h - pad_top
        valid = (
            (in_w_coord >= 0) & (in_w_coord < in_w) &
            (in_h_coord >= 0) & (in_h_coord < in_h)
        )
        in_idx = b * channels * in_h * in_w + c * in_h * in_w + in_h_coord * in_w + in_w_coord
        in_idx = tl.where(valid, in_idx, 0)
        val = tl.load(x_ptr + in_idx, mask=mask & valid, other=0.0)
        val = tl.where(val > 0, val, 0.0)
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_top, pad_bottom):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_top = pad_top
        self.pad_bottom = pad_bottom

    def forward(self, x):
        batch, channels, in_h, in_w = x.shape
        out_h = in_h + self.pad_top + self.pad_bottom
        out_w = in_w + self.pad_left + self.pad_right
        out = torch.empty((batch, channels, out_h, out_w),
                          device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pad_where_kernel[grid](
            x, out,
            batch, in_h, in_w,
            out_h, out_w,
            self.pad_left, self.pad_right, self.pad_top, self.pad_bottom,
            channels,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
