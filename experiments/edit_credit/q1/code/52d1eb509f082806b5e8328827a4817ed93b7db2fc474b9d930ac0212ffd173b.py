import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_flatten_kernel(
    x_ptr, out_ptr,
    channels, height, width,
    shift_c, shift_h,
    BLOCK: tl.constexpr,
):
    # x: [batch, channels, height, width]
    # out: [batch, channels*height*width]
    # roll along dims (1,2) with shifts (shift_c, shift_h)
    pid = tl.program_id(0)
    total = channels * height * width
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose idx into (c, h, w)
        w = idx % width
        ch = idx // width
        h = ch % height
        c = ch // height
        # source indices after roll: source = (dest - shift) mod size
        # use floored modulo to handle negatives in Triton
        sc = ((c - shift_c) % channels + channels) % channels
        sh = ((h - shift_h) % height + height) % height
        sw = w  # width not rolled
        src_idx = (sc * height + sh) * width + sw
        val = tl.load(x_ptr + pid * total + src_idx, mask=mask, other=0.0)
        tl.store(out_ptr + pid * total + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        shift_c, shift_h = self.shift_amount
        out = torch.empty((batch, channels * height * width), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (batch,)
        _roll_flatten_kernel[grid](
            x, out,
            channels, height, width,
            shift_c, shift_h,
            BLOCK=BLOCK,
        )
        return out
