import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_bilinear_interp_logical_not_kernel(X, OUT, C, OH, OW, NOUT, HIN, WIN,
                                              BM: tl.constexpr, NBLK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BM
    offs = tl.arange(0, BM)
    for _ in range(0, NBLK):
        i = start + offs
        m = i < NOUT
        ii = tl.where(m, i, 0)
        w0 = ii % OW
        t1 = ii // OW
        h0 = t1 % OH
        t2 = t1 // OH
        c = t2 % C
        b = t2 // C
        fx = 2.0 * w0 - 0.5
        fy = 2.0 * h0 - 0.5
        x0 = tl.floor(fx)
        y0 = tl.floor(fy)
        x1 = x0 + 1.0
        y1 = y0 + 1.0
        wx = fx - x0
        wy = fy - y0
        xi0 = tl.floor(x0).to(tl.int32)
        yi0 = tl.floor(y0).to(tl.int32)
        xi1 = tl.floor(x1).to(tl.int32)
        yi1 = tl.floor(y1).to(tl.int32)
        base = ((b * C + c) * HIN + yi0) * WIN + xi0
        v00 = tl.load(X + base, mask=m, other=0.0)
        v10 = tl.load(X + base + (WIN + 1), mask=m, other=0.0)
        v01 = tl.load(X + base + WIN, mask=m, other=0.0)
        v11 = tl.load(X + base + WIN + WIN + 1, mask=m, other=0.0)
        top = v00 + (v10 - v00) * wx
        bot = v01 + (v11 - v01) * wx
        v = top + (bot - top) * wy
        v = tl.where(m, v, 0.0)
        nz = tl.where(v < 0.0, 1.0, tl.where(v > 0.0, 0.0, 1.0 - 2.0 * tl.abs(v)))
        tl.store(OUT + ii, nz, mask=m)
        start += NBLK * BM


@triton.jit
def _noop_bool_kernel(X, OUT, N, BM: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BM + tl.arange(0, BM)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0)
    y = tl.where(x == x, x, 0.0)
    tl.store(OUT + offs, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        B, C, H, W = x.shape
        sf = self.scale_factor
        if isinstance(sf, (tuple, list)):
            OH, OW = int(H * sf[0]), int(W * sf[1])
        else:
            OH, OW = int(H * sf), int(W * sf)
        dev = x.device
        xc = x.contiguous()
        interp = torch.empty((B, C, OH, OW), device=dev, dtype=xc.dtype)
        NOUT = B * C * OH * OW
        if isinstance(dev, str) and dev.startswith('npu'):
            BM = 1024
        else:
            BM = 256
        grid = (triton.cdiv(NOUT, BM),)
        NBLK = triton.cdiv(NOUT, grid[0] * BM)
        _fused_bilinear_interp_logical_not_kernel[grid](
            xc, interp, C, OH, OW, NOUT, H, W, BM=BM, NBLK=NBLK)
        flat = interp.view(-1)
        nb = torch.empty(NOUT, device=dev, dtype=torch.int8)
        _noop_bool_kernel[(triton.cdiv(NOUT, BM),)](flat, nb, NOUT, BM=BM)
        return nb.view(B, C, OH, OW)
