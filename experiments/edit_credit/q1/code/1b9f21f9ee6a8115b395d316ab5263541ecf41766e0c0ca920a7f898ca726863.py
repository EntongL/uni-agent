import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(X, OUT, N, HW, W, C, sf, BLOCK: tl.constexpr):
    # Row-major [B, C, HW]; HW contiguous. One program per (b, hw) row (N = B*HW).
    # CANN Triton auto-broadcasts the whole tl.arange(0, BLOCK) tile up to the tile
    # width for any channel-indexed load, which aborts (e.g. "1024 and 3"). So the
    # channel tile's base is kept SCALAR (base + arange(BC)*HW, never a tile-width
    # vector) and each channel is stored at a SCALAR address (base + cc*HW), so no
    # tile-width vector ever sits at channel stride. Every load/store address is a
    # single rank-1 vector + scalars; scalar // and % follow the proven sibling idiom.
    pid = tl.program_id(0)
    b = pid // HW
    hw = pid % HW
    h = hw // W
    w = hw - h * W
    base = (b * HW + h * W + w) * C
    for cc in tl.range(0, C):
        xv = tl.load(X + base + tl.arange(0, C) * HW)
        xm = tl.max(xv, 0)
        x = tl.load(X + base + cc)
        tl.store(OUT + base + cc, x * sf * xm)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape[0], x.shape[self.dims], x.shape[self.dims + 1], x.shape[self.dims + 2]
        HW = H * W
        out = torch.empty_like(x)
        _maxmul_kernel[(B * HW,)](x, out, B * HW, HW, W, C, float(self.scaling_factor), BLOCK=1)
        return out
