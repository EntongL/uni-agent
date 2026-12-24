import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(X, W, OUT,
                      B, C, HW,
                      TILE_HW: tl.constexpr):
    # each program handles one (b, hw_tile) and loops over all channels C
    b = tl.program_id(0)
    hw_blk = tl.program_id(1)

    hw_start = hw_blk * TILE_HW
    hw_offs = hw_start + tl.arange(0, TILE_HW)
    hw_mask = hw_offs < HW

    # running max over channels
    acc = tl.full((TILE_HW,), float("-inf"), dtype=X.dtype.element_ty)

    for c in tl.range(0, C):
        # load tile for this (b, c, hw)
        # x[b, c, h*w] with hw index
        offs = b * (C * HW) + c * HW + hw_offs
        x = tl.load(X + offs, mask=hw_mask, other=float("-inf"))
        w = tl.load(W + c)
        # prelu: max(x, w*x)
        xp = tl.where(x < 0, x * w, x)
        acc = tl.maximum(acc, xp)

    offs_out = b * HW + hw_offs
    tl.store(OUT + offs_out, acc, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, Wd = x.shape
        HW = H * Wd
        out = torch.empty((B, H, Wd), device=x.device, dtype=x.dtype)

        TILE_HW = 256
        if HW <= TILE_HW:
            TILE_HW = triton.next_power_of_2(HW)
        grid = (B, triton.cdiv(HW, TILE_HW))

        _prelu_max_kernel[grid](
            x, self.prelu.weight, out,
            B, C, HW,
            TILE_HW=TILE_HW,
        )
        return out
