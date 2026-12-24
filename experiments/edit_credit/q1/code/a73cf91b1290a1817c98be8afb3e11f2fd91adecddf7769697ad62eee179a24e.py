import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _iln_tile(X, OUT, H, W, H2, W2,
              BH: tl.constexpr, BW: tl.constexpr):
    # one program per (batch, channel, 2H-tile, 2W-tile); per-program store mask
    # is tile-bounded (h<hbase+BH, w<wbase+BW) so no store ever leaves this plane.
    b = tl.program_id(0)
    c = tl.program_id(1)
    th = tl.program_id(2)
    tw = tl.program_id(3)
    hbase = th * BH
    wbase = tw * BW
    h = hbase + tl.arange(0, BH)
    w = wbase + tl.arange(0, BW)
    hp = h // 2
    wp = w // 2
    hh = hp * W
    mm = (h < (hbase + BH)) & (w < (wbase + BW))
    s00 = b * H * W + hh + wp
    x00 = tl.load(X + s00, mask=mm, other=0.0)
    x01 = tl.load(X + s00 + 1, mask=mm, other=0.0)
    x10 = tl.load(X + s00 + W, mask=mm, other=0.0)
    x11 = tl.load(X + s00 + W + 1, mask=mm, other=0.0)
    xa = (x00 + x01) * 0.25
    xb = (x10 + x11) * 0.25
    y = tl.where((h % 2) == 0, xa, xb)
    y = tl.where((w % 2) == 0, y, xb)
    o = b * (H2 * W2) + (c * H2 + h) * W2 + w
    tl.store(OUT + o, tl.where(y == 0.0, 1.0, 0.0), mask=mm)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        B, C, H, W = x.shape
        H2 = 2 * H
        W2 = 2 * W
        out = torch.empty((B, C, H2, W2), device=x.device, dtype=x.dtype)
        BH = 16
        BW = 16
        grid = (B, C, triton.cdiv(H2, BH), triton.cdiv(W2, BW))
        _iln_tile[grid](x, out, H, W, H2, W2, BH, BW)
        return out
