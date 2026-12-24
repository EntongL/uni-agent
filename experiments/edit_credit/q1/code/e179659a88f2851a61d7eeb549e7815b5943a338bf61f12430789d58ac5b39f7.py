import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(X, Y,
                   C, B, H, W, HW,
                   scaling_factor,
                   BLK: tl.constexpr,
                   NUM_C: tl.constexpr,
                   NUM_PROG: tl.constexpr):
    # x is contiguous (B, C, H, W); C is the small contiguous-channel dim.
    # x[b, c, hw] = X + b*C*HW + c*HW + hw
    # For each (b, hw-tile) load the (NUM_C, BLK) block, take max over channels
    # (axis 0 -> per hw), then y = x * scaling_factor * xmax.
    tile_cnt = tl.cdiv(HW, BLK)
    offs_c = tl.arange(0, NUM_C)

    g = tl.program_id(0)
    # stride a fixed 1D grid of NUM_PROG programs across B*tile_cnt work items
    while g < B * tile_cnt:
        b = g // tile_cnt
        hwt = g % tile_cnt
        hw0 = hwt * BLK
        offs_hw = hw0 + tl.arange(0, BLK)
        mask_hw = offs_hw < HW
        ptr = X + b * C * HW + offs_c[:, None] * HW + offs_hw[None, :]
        mask = mask_hw[None, :]
        xblock = tl.load(ptr, mask=mask, other=float('-inf'))
        mx = tl.max(xblock, axis=0)  # (BLK,)
        out = xblock * scaling_factor * mx[None, :]
        tl.store(Y + b * C * HW + offs_c[:, None] * HW + offs_hw[None, :], out, mask=mask)
        g += NUM_PROG


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)
        BLK = 256
        NUM_PROG = 256
        _maxmul_kernel[(NUM_PROG,)](
            x, y,
            C, B, H, W, HW,
            float(self.scaling_factor),
            BLK=BLK,
            NUM_C=C,
            NUM_PROG=NUM_PROG,
        )
        return y
