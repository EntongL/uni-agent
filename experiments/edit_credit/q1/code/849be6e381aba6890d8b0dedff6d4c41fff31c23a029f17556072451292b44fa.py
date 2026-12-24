import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(x_ptr, y_ptr,
                    B, H, W, HW,
                    SCALE,
                    CH: tl.constexpr,
                    BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each program owns one (b, h) spatial row
    # (a contiguous 1D HW strip) and loops its pixels in tiles.  Within a
    # pixel the CH channels are contiguous: addr = base + c*HW + hw.
    pid = tl.program_id(0)
    nsp = tl.num_programs(0)
    sp_total = B * H

    for s in tl.range(pid, sp_total, nsp):
        b = s // H
        h = s % H
        base = (b * CH * H + h) * W  # == (b*CH+h)*HW

        offs = tl.arange(0, BLOCK_SIZE)
        # 1) load the CH-channel strip of this pixel, reduce its max.
        strip = tl.load(x_ptr + base + offs * HW, mask=offs < CH, other=float('-inf'))
        m = tl.max(strip, axis=0)

        # 2) elementwise over the contiguous HW strip: out = x * SCALE * m
        for hw in tl.range(0, HW):
            val = tl.load(x_ptr + base + hw + offs * HW, mask=offs < CH, other=0.0)
            tl.store(y_ptr + base + hw + offs * HW, mask=offs < CH,
                     val * SCALE * m)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        y = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        CH = C
        BLOCK_SIZE = triton.next_power_of_2(CH)
        grid = (256,)
        _max_mul_kernel[grid](
            x, y,
            B, H, W, HW,
            float(self.scaling_factor),
            CH=CH,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
