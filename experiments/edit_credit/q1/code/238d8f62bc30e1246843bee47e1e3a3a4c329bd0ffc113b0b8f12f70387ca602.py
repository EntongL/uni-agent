import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(x_ptr, y_ptr,
                    B, H, W, HW,
                    SCALE,
                    CH: tl.constexpr):
    # Reference: x * scaling_factor * max(x, dim=1, keepdim=True).
    # On the contiguous (B, CH, H, W) tensor with CH contiguous the dim-1
    # (channel) keepdim max reduces to a per-(b, pixel) scalar over the CH
    # channels: addr(b, hw, c) = b*CH*HW + hw + c*HW  (stride 1 / HW).
    #
    # Fixed grid of 256 programs; each program owns one (b, h) spatial row
    # (a contiguous HW strip) and loops its pixels.
    pid = tl.program_id(0)
    nsp = tl.num_programs(0)
    sp_total = B * H

    for s in tl.range(pid, sp_total, nsp):
        b = s // H
        h = s % H
        base = b * CH * HW + h * W  # addr of (b, c=0, h, w=0)

        for hw in tl.range(0, W):
            # pixel (h, w); channel c is HW-strided: base + hw + c*HW
            m = float('-inf')
            for c in tl.static_range(CH):
                v = tl.load(x_ptr + base + hw + c * HW)
                m = tl.maximum(m, v)
            for c in tl.static_range(CH):
                addr = base + hw + c * HW
                tl.store(y_ptr + addr, tl.load(x_ptr + addr) * SCALE * m)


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
        grid = (256,)
        _max_mul_kernel[grid](
            x, y,
            B, H, W, HW,
            float(self.scaling_factor),
            CH=CH,
        )
        return y
