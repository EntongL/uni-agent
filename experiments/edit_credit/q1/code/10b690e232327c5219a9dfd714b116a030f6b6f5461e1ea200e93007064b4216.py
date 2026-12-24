import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_acos_kernel(X, SV, Out,
                           B, C, H, W, HW, CHW,
                           amin, amax,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    total = B * C * HW

    mask = offs < total

    # decompose flat index (B, C, H, W) contiguous
    w = offs % W
    hw = offs // W
    h = hw % H
    chw = offs // HW
    c = chw % C
    # b = chw // C  (not needed for sub_value)

    x = tl.load(X + offs, mask=mask)
    sv = tl.load(SV + c, mask=mask)

    y = x - sv
    y = tl.maximum(y, amin)
    y = tl.minimum(y, amax)
    y = tl.math.acos(y)

    tl.store(Out + offs, y, mask=mask)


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

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _sub_clamp_acos_kernel[grid](
            x, self.sub_value, out,
            B, C, H, W, HW, C * HW,
            self.acos_min, self.acos_max,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
