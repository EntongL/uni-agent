import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(
    x_ptr,          # input:  (B, 2C, H, W)
    out_ptr,        # output: (B, C, H, W)
    B, C, H, W,
    HW,             # H * W
    BLOCK_HW: tl.constexpr,
):
    pid_bc = tl.program_id(0)   # over B * C
    pid_hw = tl.program_id(1)   # over HW tiles

    b = pid_bc // C
    c = pid_bc % C

    hw_block_start = pid_hw * BLOCK_HW
    hw_off = hw_block_start + tl.arange(0, BLOCK_HW)
    hw_mask = hw_off < HW

    # input row for (b, c) and (b, c + C)
    # element index in x for channel ch, hw: ((b * 2C + ch) * H + h) * W + w
    # = (b * 2C + ch) * HW + hw   (since HW = H*W and layout is contiguous over h,w)
    base_b = b * (2 * C) * HW
    off1 = base_b + c * HW + hw_off
    off2 = base_b + (c + C) * HW + hw_off

    mask = hw_mask
    x1 = tl.load(x_ptr + off1, mask=mask)
    x2 = tl.load(x_ptr + off2, mask=mask)

    x1 = tl.log1p(x1)
    x2 = tl.log1p(x2)

    res = x1 * tl.sigmoid(x2)

    # output index for (b, c, hw): (b * C + c) * HW + hw
    ooff = (b * C + c) * HW + hw_off
    tl.store(out_ptr + ooff, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        B, twoC, H, W = x.shape
        C = twoC // 2
        HW = H * W
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)

        BLOCK_HW = 32
        # number of hw tiles per (b,c)
        num_hw_tiles = triton.cdiv(HW, BLOCK_HW)
        grid = (B * C, num_hw_tiles)
        _log1p_glu_kernel[grid](x, out, B, C, H, W, HW, BLOCK_HW=BLOCK_HW)
        return out
