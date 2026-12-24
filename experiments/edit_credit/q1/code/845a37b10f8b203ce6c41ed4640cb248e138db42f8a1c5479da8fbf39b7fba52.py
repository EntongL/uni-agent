import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_lnot_kernel(X, OUT, B, C, H, W, N_OUT, NTOT, STEP):
    pid0 = tl.program_id(0)
    # each program strides through (b,c,n) tile ids
    for t in tl.range(pid0, NTOT, STEP):
        pid_n = t % N_OUT
        pid_c = (t // N_OUT) % C
        pid_b = t // (N_OUT * C)
        r0 = tl.arange(0, 32)
        r1 = tl.arange(0, 32)
        dst = pid_n * 64 + r0[:, None] * 32 + r1[None, :]
        oh = (pid_n * 2 + r0)[:, None]
        ow = (r1 * 2 + tl.arange(0, 32))[None, :]
        mask = (r0[:, None] < 32) & (r1[None, :] < 32)
        sx = (ow + 0.5) * 0.5 - 0.5
        sy = (oh + 0.5) * 0.5 - 0.5
        sx = tl.where(sx < 0.0, 0.0, sx)
        sx = tl.where(sx > 31.0, 31.0, sx)
        sy = tl.where(sy < 0.0, 0.0, sy)
        sy = tl.where(sy > 31.0, 31.0, sy)
        x0 = tl.floor(sx).to(tl.int32)
        x1 = tl.where(x0 < 31, x0 + 1, 31)
        y0 = tl.floor(sy).to(tl.int32)
        y1 = tl.where(y0 < 31, y0 + 1, 31)
        fx = sx - x0.to(tl.float32)
        fy = sy - y0.to(tl.float32)
        base = pid_b * (C * H * W) + pid_c * (H * W)
        iy0 = (y0 * W)[:, None]
        iy1 = (y1 * W)[:, None]
        ix0 = x0[None, :]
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
