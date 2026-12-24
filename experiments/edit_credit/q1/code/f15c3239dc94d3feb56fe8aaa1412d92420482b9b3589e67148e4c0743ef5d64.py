import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr, HW, TILE_HW: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + (b * tl.num_programs(1) + c) * HW

    offs = tl.arange(0, TILE_HW)
    mask = offs < HW
    x = tl.load(base + offs, mask=mask, other=0.0)

    # NPU F.hardsigmoid(x) == clamp((x + 3) / 6, 0, 1)
    y = (x + 3.0) / 6.0
    y = tl.maximum(0.0, y)
    y = tl.minimum(1.0, y)

    s = tl.sum(y, axis=0)
    mean = s / HW
    tl.store(out_ptr + b * tl.num_programs(1) + c, mean)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, C), dtype=x.dtype, device=x.device)

        TILE_HW = 1
        while TILE_HW < HW:
            TILE_HW *= 2

        _hardsigmoid_mean_kernel[(B, C)](x, out, HW, TILE_HW=TILE_HW)
        return out
