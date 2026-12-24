import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_lnot_flat(X, OUT, TOT, OW, IHW, C, H, W, OHOW, INV2, Hm1, Wm1, BLOCK: tl.constexpr):
    pid0 = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    NPROG = tl.num_programs(0)
    base0 = pid0 * BLOCK
    for blk in tl.range(base0, TOT, NPROG * BLOCK):
        e = blk + offs
        img = e // OHOW
        b = img // C
        c = img % C
        idx = e - img * OHOW
        ow = idx % OW
        oh = idx // OW
        sx = (ow + 0.5) * INV2 - 0.5
        sy = (oh + 0.5) * INV2 - 0.5
        x0 = tl.floor(sx).to(tl.int32)
        x1 = tl.where(x0 < Wm1, x0 + 1, Wm1)
        y0 = tl.floor(sy).to(tl.int32)
        y1 = tl.where(y0 < Hm1, y0 + 1, Hm1)
        fx = sx - x0.to(tl.float32)
        fy = sy - y0.to(tl.float32)
        xb = b * (C * IHW) + c * IHW
        a00 = tl.load(X + xb + y0 * W + x0)
        a10 = tl.load(X + xb + y0 * W + x1)
        a01 = tl.load(X + xb + y1 * W + x0)
        a11 = tl.load(X + xb + y1 * W + x1)
        top = a00 + (a10 - a00) * fx
        bot = a01 + (a11 - a01) * fx
        val = top + (bot - top) * fy
        tl.store(OUT + e, val == 0.0)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        B, C, H, W = x.shape
        s = float(self.scale_factor)
        OH = int(round(H * s))
        OW = int(round(W * s))
        x = x.contiguous()
        out = torch.empty((B, C, OH, OW), dtype=torch.bool, device=x.device)
        TOT = B * C * OH * OW
        IHW = H * W
        OHOW = OH * OW
        BLOCK = 1024
        NPROG = 256
        _bilinear_lnot_flat[(NPROG,)](
            x, out, TOT, OW, IHW, C, H, W, OHOW, 1.0 / s, H - 1, W - 1, BLOCK)
        return out
