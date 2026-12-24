import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference shapes: x (B=128, C=32, H=64, W=64), y (128, 64, 64, 64),
# repeat_times R=2 on dim=1.  Innermost dim W and H*W are fixed for this task,
# so the tile size and x strides are baked in as tl.constexpr kernel parameters
# (Triton @jit kernels cannot read plain module-level globals).

@triton.jit
def _rim_kernel(x_ptr, y_ptr, out_ptr, R,
                HW: tl.constexpr, W: tl.constexpr):
    pid = tl.program_id(0)
    # Each program owns one contiguous W-wide block of y (y fully contiguous).
    # y block index b = (m * N + n) * P + p,  y base offset = b * W + w.
    # x source channel for block b is c = n // R; x offset =
    #   m * HW + (n // R) * HW + p * W.
    base = pid * W
    m = base // HW
    rem = base - m * HW
    n = rem // W
    p = rem - n * W
    x_base = m * HW + (n // R) * HW + p * W

    w = tl.arange(0, W)
    xv = tl.load(x_ptr + x_base + w)
    yv = tl.load(y_ptr + base + w)
    r = tl.maximum(xv, yv)
    tl.store(out_ptr + base + w, r)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        R = self.repeat_times
        x = x.contiguous()
        y = y.contiguous()
        B, C, H, W = x.shape
        N = C * R
        M = B
        P = H
        HW = H * W
        out = torch.empty_like(y)
        grid = (M * N * P,)
        _rim_kernel[grid](x, y, out, R, HW=HW, W=W)
        return out
