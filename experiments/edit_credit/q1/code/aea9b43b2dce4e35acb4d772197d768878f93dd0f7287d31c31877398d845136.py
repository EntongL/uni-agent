import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_lnot_kernel(X, OUT, B, C, H, W, OH, OW, INV2, NTOT, STEP):
    # X: (B,C,H,W) float32 ; OUT: (B,C,OH,OW) bool
    # generic bilinear upsample (scale handled by INV2 = 1/scale) + logical_not
    pid0 = tl.program_id(0)
    for t in tl.range(pid0, NTOT, STEP):
        # decompose t over (b, c, oy_tile, ox_tile)
        # tiles per image: TY = OH//32, TX = OW//32
        # handle last tiles by masking; assume OH,OW multiples of 32 for speed path
        r0 = tl.arange(0, 32)
        r1 = tl.arange(0, 32)
        TY = OH // 32
        TX = OW // 32
        txy = t % (TY * TX)
        bc = t // (TY * TX)
        pid_b = bc // C
        pid_c = bc % C
        oyb = (txy // TX) * 32
        oxb = (txy % TX) * 32
        oh = oyb + r0[:, None]                 # [32,1] output row
        ow = oxb + r1[None, :]                 # [1,32] output col
        omask = (r0[:, None] < OH - oyb) & (r1[None, :] < OW - oxb)
        sx = (ow + 0.5) * INV2 - 0.5           # [1,32]
        sy = (oh + 0.5) * INV2 - 0.5           # [32,1]
        x0 = tl.floor(sx).to(tl.int32)
        x1 = tl.where(x0 < (W - 1), x0 + 1, (W - 1))
        y0 = tl.floor(sy).to(tl.int32)
        y1 = tl.where(y0 < (H - 1), y0 + 1, (H - 1))
        fx = sx - x0.to(tl.float32)            # [1,32]
        fy = sy - y0.to(tl.float32)            # [32,1]
        base = pid_b * (C * H * W) + pid_c * (H * W)
        iy0 = (y0 * W)[:, None]
        iy1 = (y1 * W)[:, None]
        ix0 = x0[None, :]
        ix1 = x1[None, :]
        a00 = tl.load(X + base + iy0 + ix0, mask=omask, other=0.0)
        a10 = tl.load(X + base + iy0 + ix1, mask=omask, other=0.0)
        a01 = tl.load(X + base + iy1 + ix0, mask=omask, other=0.0)
        a11 = tl.load(X + base + iy1 + ix1, mask=omask, other=0.0)
        top = a00 + (a10 - a00) * fx
        bot = a01 + (a11 - a01) * fx
        val = top + (bot - top) * fy
        outv = val == 0.0
        dst = pid_b * (C * OH * OW) + pid_c * (OH * OW) + oh * OW + ow
        tl.store(OUT + dst, outv, mask=omask)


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
        if self.mode != "bilinear" or not self.align_corners is False or s <= 0:
            xf = F.interpolate(x, scale_factor=self.scale_factor,
                               mode=self.mode, align_corners=self.align_corners)
            return torch.logical_not(xf)
        INV2 = 1.0 / s
        TY = OH // 32
        TX = OW // 32
        if TY * TX * 32 * 32 < OH * OW or OH % 32 != 0 or OW % 32 != 0:
            xf = F.interpolate(x, scale_factor=self.scale_factor,
                               mode=self.mode, align_corners=self.align_corners)
            return torch.logical_not(xf)
        NTOT = B * C * TY * TX
        NPROG = 256
        grid = (NPROG,)
        _bilinear_lnot_kernel[grid](x, out, B, C, H, W, OH, OW, INV2, NTOT, NPROG)
        return out
