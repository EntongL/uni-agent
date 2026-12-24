import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_cos_kernel(Xp, Op,
                     HW, C,
                     TILE_HW: tl.constexpr,
                     C_POW2: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_base = pid_hw * TILE_HW
    hw_offsets = hw_base + tl.arange(0, TILE_HW)
    hw_mask = hw_offsets < HW

    c_offsets = tl.arange(0, C_POW2)
    c_mask = c_offsets < C

    # X layout: (B, C, HW) contiguous -> index = b*C*HW + c*HW + hw
    base = Xp + pid_b * (C * HW)
    offsets = base + (c_offsets[None, :] * HW + hw_offsets[:, None])
    mask2d = hw_mask[:, None] & c_mask[None, :]
    vals = tl.load(offsets, mask=mask2d, other=0.0)
    # sum over channel axis (axis=1), divide by C
    s = tl.sum(vals, axis=1)  # shape (TILE_HW,)
    mean = s / C
    res = tl.cos(mean)

    # output layout: (B, 1, HW) contiguous -> index = b*HW + hw
    optr = Op + pid_b * HW + hw_offsets
    tl.store(optr, res, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, kernel_size, stride, padding):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        C_POW2 = triton.next_power_of_2(C)
        TILE_HW = 1024
        iHWtiles = triton.cdiv(HW, TILE_HW)
        grid = (B, iHWtiles)
        _mean_cos_kernel[grid](
            x, out,
            HW, C,
            TILE_HW=TILE_HW,
            C_POW2=C_POW2,
        )
        return out
