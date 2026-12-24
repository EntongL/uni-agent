import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(
    x_ptr, out_ptr,
    B, C, H, W, OH, OW,
    PL, PT, PR, PB,
    const_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * OH * OW

    valid = offs < total
    # de-interleave: last dim W, then H, then C, then B
    rem = offs
    ow = rem % OW
    rem1 = rem // OW
    oh = rem1 % OH
    rem2 = rem1 // OH
    c = rem2 % C
    rem3 = rem2 // C
    b = rem3 // C

    # input coordinate (pad_size = (PL, PT, PR, PB) in (L,T,R,B) order)
    iw = ow - PL
    ih = oh - PT

    inb = (b < B) & (c < C) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
    inb = inb & valid

    src_off = ((b * C + c) * H + ih) * W + iw
    src_off = tl.where(inb, src_off, 0)

    xv = tl.load(x_ptr + src_off, mask=inb, other=const_value)

    cond = xv > 0.5
    yv = tl.where(cond, xv * 2.0, xv / 2.0)

    tl.store(out_ptr + offs, yv, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad_size = tuple(pad_size)
        self.constant_value = float(constant_value)
        self.where_condition = where_condition

    def forward(self, x):
        B, C, H, W = x.shape
        PL, PT, PR, PB = self.pad_size
        OH = H + PT + PB
        OW = W + PL + PR
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        total = B * C * OH * OW
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_where_kernel[grid](
            x, out,
            B, C, H, W, OH, OW,
            PL, PT, PR, PB,
            self.constant_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
