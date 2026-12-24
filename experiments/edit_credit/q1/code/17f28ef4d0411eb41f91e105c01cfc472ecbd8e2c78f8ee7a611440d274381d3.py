import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _sub_clamp_acos_kernel(
    Xp, SVp, Op,
    B, C, H, W,
    amax_const, amin_const,
    HW,
    TOTAL,
    NPROG,
    BLOCK_SIZE: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK_SIZE
    step = NPROG * BLOCK_SIZE
    HWc = HW
    Cc = C
    for base in tl.range(start, TOTAL, step):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < TOTAL

        bc_hw = offs // HWc
        b = bc_hw // Cc
        c = bc_hw % Cc

        x = tl.load(Xp + offs, mask=mask)
        sv = tl.load(SVp + c, mask=mask)

        y = x - sv
        y = tl.maximum(tl.minimum(y, amax_const), amin_const)
        y = libdevice.acos(y)

        tl.store(Op + offs, y, mask=mask)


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
        total = B * C * H * W
        out = torch.empty_like(x)

        BLOCK_SIZE = 1024
        exact = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        NPROG = 256 if exact > 256 else exact
        grid = (NPROG,)
        _sub_clamp_acos_kernel[grid](
            x, self.sub_value, out,
            B, C, H, W,
            self.acos_max, self.acos_min,
            HW,
            total,
            NPROG,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
