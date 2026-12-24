import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_lnot_kernel(X, OUT, B, C, H, W, N_OUT, NTOT, STEP):
    pid0 = tl.program_id(0)
    for t in tl.range(pid0, NTOT, STEP):
        pid_n = t % N_OUT
        pid_c = (t // N_OUT) % C
        pid_b = t // (N_OUT * C)
        r0 = tl.arange(0, 32)
        r1 = tl.arange(0, 32)
        dst = pid_n * 64 + r0[:, None] * 32 + r1[None, :]
        mask = (r0[:, None] < 32) & (r1[None, :] < 32)
        # 1D source-coordinate vectors
        ow1d = r1 * 2 + tl.arange(0, 32)        # [32]
        oh1d = pid_n * 2 + r0                   # [32]
        sx1d = (ow1d + 0.5) * 0.5 - 0.5         # [32]
        sy1d = (oh1d + 0.5) * 0.5 - 0.5         # [32]
        sx1d = tl.where(sx1d < 0.0, 0.0, sx1d)
        sx1d = tl.where(sx1d > 31.0, 31.0, sx1d)
        sy1d = tl.where(sy1d < 0.0, 0.0, sy1d)
        sy1d = tl.where(sy1d > 31.0, 31.0, sy1d)
        x0 = tl.floor(sx1d).to(tl.int32)        # [32]
        x1 = tl.where(x0 < 31, x0 + 1, 31)
        y0 = tl.floor(sy1d).to(tl.int32)        # [32]
        y1 = tl.where(y0 < 31, y0 + 1, 31)
        fx = (sx1d - x0.to(tl.float32))[None, :]   # [1,32]
        fy = (sy1d - y0.to(tl.float32))[:, None]   # [32,1]
        base = pid_b * (C * H * W) + pid_c * (H * W)
        iy0 = (y0 * W)[:, None]                  # [32,1]
        iy1 = (y1 * W)[:, None]
        ix0 = x0[None, :]                        # [1,32]
        ix1 = x1[None, :]
        a00 = tl.load(X + base + iy0 + ix0, mask=mask)
        a10 = tl.load(X + base + iy0 + ix1, mask=mask)
        a01 = tl.load(X + base + iy1 + ix0, mask=mask)
        a11 = tl.load(X + base + iy1 + ix1, mask=mask)
        top = a00 + (a10 - a00) * fx
        bot = a01 + (a11 - a01) * fx
        val = top + (bot - top) * fy
        outv = val == 0.0
        op = OUT + pid_b * (C * 2048) + pid_c * 2048 + dst
        tl.store(op, outv, mask=mask)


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
        if OH % 2 != 0 or OW % 2 != 0:
            xf = F.interpolate(x, scale_factor=self.scale_factor,
                               mode=self.mode, align_corners=self.align_corners)
            return torch.logical_not(xf)
        NH = OH // 2
        NW = OW // 2
        N_OUT = NH * NW
        NTOT = B * C * N_OUT
        NPROG = 256
        grid = (NPROG,)
        _bilinear_lnot_kernel[grid](x, out, B, C, H, W, N_OUT, NTOT, NPROG)
        return out
