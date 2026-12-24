import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_acos_kernel(
    Xp, SVp, Op,
    NCHW_TOTAL,  # total elements = B*C*H*W
    B, C, H, W,
    HW,  # H*W
    C_HW,  # C*H*W
    HW_PER_C,  # H*W
    MIN_V, MAX_V,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < NCHW_TOTAL

    # offs is flat index in [b, c, h, w] NCHW contiguous layout
    # b = offs // C_HW
    # rem = offs % C_HW
    # c = rem // HW
    # hw = rem % HW
    rem = offs % C_HW
    c_idx = rem // HW_PER_C
    hw_idx = rem % HW_PER_C

    # sub_value indexed by [c, 0, 0] -> flat c_idx
    sv = tl.load(SVp + c_idx, mask=mask)

    x = tl.load(Xp + offs, mask=mask)
    x = x - sv
    x = tl.maximum(x, MIN_V)
    x = tl.minimum(x, MAX_V)
    x = tl.acos(x)
    tl.store(Op + offs, x, mask=mask)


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
        C_HW = C * H * W
        NCHW_TOTAL = B * C * H * W

        out = torch.empty_like(x)
        sub_value = self.sub_value.contiguous()

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(NCHW_TOTAL, BLOCK_SIZE),)
        _sub_clamp_acos_kernel[grid](
            x, sub_value, out,
            NCHW_TOTAL,
            B, C, H, W,
            HW,
            C_HW,
            HW,
            float(self.acos_min), float(self.acos_max),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
