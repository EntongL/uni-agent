import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# tanh(x) then softmax over dim=1 (the C axis) for a [B, C, H, W] tensor.
#
# Layout is NCHW, so the C axis is the contiguous axis and one C-row of
# length C is a contiguous memory block.  Softmax runs over that row only,
# so one C-row per program is sufficient: load the whole row, apply tanh,
# normalise, store the row.  With C = 3 the per-program working set is tiny,
# so no tiling / multi-buffer ub pressure arises.
#
# The NCHW C-row for batch b, spatial index s (0..HW-1) lives at
# addr = (b*HW + s) * C, so the C-row index is a flat scalar r = pid.
#
# Grid is 2-D, (X, Y), both dims <= 65535 (Ascend coreDim limit).  Program
# (x, y) owns a fixed block of rows starting at base_row = y*X + x, and loops
# it with tl.num_programs(0).  X*Y is chosen as a power-of-two divisor of the
# total row count (B*HW), so tiles_per_prog = B*HW // (X*Y) is exact and the
# loop covers every row exactly once with no min() guard.
# ---------------------------------------------------------------------------
@triton.jit
def _tanh_softmax_kernel(X, OUT, HW, BHW, tiles_per_prog, XN,
                         C: tl.constexpr):
    pid = tl.program_id(0)
    y = tl.program_id(1)
    base_row = y * XN + pid

    for k in tl.range(0, tiles_per_prog):
        row = base_row + k * XN
        base = row * C

        c = tl.arange(0, C)
        x = tl.load(X + base + c)

        # tanh(x) via the exp identity  tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
        e2 = tl.exp(2.0 * x)
        t = (e2 - 1.0) / (e2 + 1.0)

        # softmax over the C axis
        m = tl.max(t, 0)
        e = tl.exp(t - m)
        s = tl.sum(e, 0)
        p = e / s

        tl.store(OUT + base + c, p)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        HW = H * W
        BHW = B * HW

        # fixed 2-D grid: keep X small, push the rest into Y (<= 65535)
        XN = 256
        YN = (BHW // XN)
        tiles_per_prog = BHW // (XN * YN)      # exact when XN*YN | BHW

        grid = (XN, YN)
        _tanh_softmax_kernel[grid](x, out, HW, BHW, tiles_per_prog, XN, C=C)
        return out
