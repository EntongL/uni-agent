import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(x_ptr, out_ptr,
                       batch, in_ch, in_h, in_w,
                       left, right, top, bottom,
                       rounding_divisor,
                       BLOCK: tl.constexpr):
    # output shape: (batch, in_ch, in_h + top + bottom, in_w + left + right)
    out_h = in_h + top + bottom
    out_w = in_w + left + right
    total = batch * in_ch * out_h * out_w

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for base in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total

        # linear index in output
        ow = idx % out_w
        tmp = idx // out_w
        oh = tmp % out_h
        bc = tmp // out_h
        c = bc % in_ch
        b = bc // in_ch

        # source coords
        src_h = oh - top
        src_w = ow - left
        valid = (src_h >= 0) & (src_h < in_h) & (src_w >= 0) & (src_w < in_w)

        src_idx = ((b * in_ch + c) * in_h + src_h) * in_w + src_w
        vals = tl.load(x_ptr + src_idx, mask=mask & valid, other=0.0)
        vals = tl.math.round(vals / rounding_divisor) * rounding_divisor
        tl.store(out_ptr + idx, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        left, right, top, bottom = self.pad_width
        x = x.contiguous()
        batch, in_ch, in_h, in_w = x.shape
        out_h = in_h + top + bottom
        out_w = in_w + left + right
        out = torch.empty((batch, in_ch, out_h, out_w),
                          device=x.device, dtype=x.dtype)
        total = batch * in_ch * out_h * out_w
        BLOCK = 4096
        grid = (256,)
        _pad_round_kernel[grid](
            x, out,
            batch, in_ch, in_h, in_w,
            left, right, top, bottom,
            self.rounding_divisor,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
