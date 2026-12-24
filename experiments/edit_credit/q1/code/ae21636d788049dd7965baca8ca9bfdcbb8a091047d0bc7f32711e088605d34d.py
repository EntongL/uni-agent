import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference shapes: x (B=128, C=32, H=64, W=64), y (128, 64, 64, 64),
# repeat_times R=2 on dim=1.  Innermost dim W and H*W are fixed for this task,
# so the tile size and x strides are baked in as tl.constexpr kernel parameters
# (Triton @jit kernels cannot read plain module-level globals).
#
# The output has M*N*P = 524288 W-wide blocks, which overflows the NPU launch
# dim (>65535).  So we launch a fixed grid of 256 programs and each program
# loops over a strided subset of those blocks (tl.num_programs(0) /
# tl.program_id(0)); each iteration still handles one contiguous W-wide tile.

@triton.jit
def _rim_kernel(x_ptr, y_ptr, out_ptr, nblk, R,
                HW: tl.constexpr, W: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    w = tl.arange(0, W)
    for b in tl.range(pid, nblk, nprog):
        # y block index b = (m * N + n) * P + p,  y base offset = b * W + w.
        # x source channel for block b is c = n // R; x offset =
        #   m * HW + (n // R) * HW + p * W.
        m = b // HW
        rem = b - m * HW
        n = rem // W
        p = rem - n * W
        x_base = m * HW + (n // R) * HW + p * W
        base = b * W

        xv = tl.load(x_ptr + x_base + w)
        yv = tl.load(y_ptr + base + w)
        tl.store(out_ptr + base + w, tl.maximum(xv, yv))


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
        nblk = M * N * P
        out = torch.empty_like(y)
        grid = (256,)
        _rim_kernel[grid](x, y, out, nblk, R, HW=HW, W=W)
        return out
