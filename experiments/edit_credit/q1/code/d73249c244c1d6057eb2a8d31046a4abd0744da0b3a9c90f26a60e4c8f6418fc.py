import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_acos_kernel(
    Xp, SVp, Op,
    C,
    amax_const, amin_const,
    HW,
    TOTAL,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL

    bc_hw = offs // HW
    c = bc_hw % C

    x = tl.load(Xp + offs, mask=mask)
    sv = tl.load(SVp + c, mask=mask)

    y = x - sv
    y = tl.maximum(tl.minimum(y, amax_const), amin_const)
    one = 1.0
    inner = tl.sqrt(tl.maximum(one - y * y, 0.0))
    y = tl.atan2(inner, y)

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
        nprog = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (nprog,)
        _sub_clamp_acos_kernel[grid](
            x, self.sub_value, out,
            C,
            self.acos_max, self.acos_min,
            HW,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
