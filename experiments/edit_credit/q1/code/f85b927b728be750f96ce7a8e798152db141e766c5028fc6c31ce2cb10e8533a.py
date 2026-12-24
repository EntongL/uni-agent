import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(
    x_ptr, out_ptr,
    in_h, in_w,
    out_h, out_w,
    pad_left, pad_right, pad_top, pad_bottom,
    channels,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # total output elements
    total = out_h * out_w * channels
    # loop tiles with num_programs
    num_prog = tl.num_programs(0)
    for base in range(0, total, BLOCK * num_prog):
        idx = base + pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        # idx layout: [channel, h, w]
        w = idx % out_w
        h = (idx // out_w) % out_h
        c = idx // (out_w * out_h)
        # map to input coords
        in_w_coord = w - pad_left
        in_h_coord = h - pad_top
        valid = (
            (in_w_coord >= 0) & (in_w_coord < in_w) &
            (in_h_coord >= 0) & (in_h_coord < in_h)
        )
        # input index: [c, in_h, in_w]
        in_idx = c * in_h * in_w + in_h_coord * in_w + in_w_coord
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
        in_h, in_w = x.shape[2], x.shape[3]
        channels = x.shape[1]
        out_h = in_h + self.pad_top + self.pad_bottom
        out_w = in_w + self.pad_left + self.pad_right
        out = torch.empty((x.shape[0], channels, out_h, out_w),
                          device=x.device, dtype=x.dtype)
        # x is [batch, channels, h, w]; process per batch via channel dim offset
        # We handle batch by treating batch*channels as combined channel index.
        # Simpler: loop over batch in python (batch=16 small)
        for b in range(x.shape[0]):
            xb = x[b]
            ob = out[b]
            total = out_h * out_w * channels
            BLOCK = 1024
            grid = (256,)
            _pad_where_kernel[grid](
                xb, ob,
                in_h, in_w,
                out_h, out_w,
                self.pad_left, self.pad_right, self.pad_top, self.pad_bottom,
                channels,
                BLOCK=BLOCK,
                num_warps=4,
            )
        return out
