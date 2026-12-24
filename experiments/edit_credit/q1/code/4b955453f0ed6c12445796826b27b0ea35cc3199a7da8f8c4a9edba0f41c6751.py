import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_full(x_ptr, out_ptr,
                    batch, in_c, in_h, in_w,
                    pad_left, pad_right, pad_top, pad_bottom,
                    rounding_divisor,
                    BLOCK: tl.constexpr):
    out_h = in_h + pad_top + pad_bottom
    out_w = in_w + pad_left + pad_right
    total = batch * in_c * out_h * out_w
    for base in range(tl.program_id(0) * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose: ow fastest, then oh, then c, then b
        ow = idx % out_w
        rem = idx // out_w
        oh = rem % out_h
        rem2 = rem // out_h
        c = rem2 % in_c
        b = rem2 // in_c
        ih = oh - pad_top
        iw = ow - pad_left
        valid = (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w) & mask
        in_idx = b * in_c * in_h * in_w + c * in_h * in_w + ih * in_w + iw
        in_idx = tl.where(valid, in_idx, 0)
        val = tl.load(x_ptr + in_idx, mask=valid, other=0.0)
        val = tl.math.round(val / rounding_divisor) * rounding_divisor
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        x = x.contiguous()
        batch, in_c, in_h, in_w = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        out_h = in_h + pad_top + pad_bottom
        out_w = in_w + pad_left + pad_right
        out = torch.empty((batch, in_c, out_h, out_w), device=x.device, dtype=x.dtype)
        BLOCK = 8192
        grid = (256,)
        _pad_round_full[grid](
            x, out,
            batch, in_c, in_h, in_w,
            pad_left, pad_right, pad_top, pad_bottom,
            self.rounding_divisor,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
