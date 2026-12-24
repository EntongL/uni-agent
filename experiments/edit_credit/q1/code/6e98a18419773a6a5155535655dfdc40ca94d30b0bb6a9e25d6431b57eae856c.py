import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _sub_clamp_acos_1d(Xp, Sp, Op,
                       B, C, HW,
                       acos_min, acos_max,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * HW
    mask = offs < total

    # offs index into flattened x[b, c, hw] in row-major: idx = ((b*C)+c)*HW + hw
    hw = offs % HW
    bc = offs // HW
    c = bc % C

    # x offset (linear row-major over contiguous (B, C, HW))
    x_off = offs
    # sub_value[c] offset
    s_off = c

    xv = tl.load(Xp + x_off, mask=mask, other=0.0)
    sv = tl.load(Sp + s_off, mask=mask, other=0.0)

    y = xv - sv
    y = tl.maximum(y, acos_min)
    y = tl.minimum(y, acos_max)
    y = libdevice.acos(y)

    tl.store(Op + x_off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, sub_value_shape, acos_min, acos_max):
        super().__init__()
        self.sub_value = nn.Parameter(torch.randn(sub_value_shape))
        self.acos_min = acos_min
        self.acos_max = acos_max

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        total = B * C * HW
        out = torch.empty_like(x)

        sv = self.sub_value  # shape (C, 1, 1)
        sv_flat = sv.reshape(C)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _sub_clamp_acos_1d[grid](
            x, sv_flat, out,
            B, C, HW,
            self.acos_min, self.acos_max,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
