import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _interp_ln_kernel(X, OUT, C, H, W, H2, W2, scale, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    cb = tl.program_id(1)
    off = tl.program_id(2) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o = tl.arange(0, BLOCK_SIZE)
    oh = off // W2
    ow = off % W2
    c = cb

    s1 = (oh + 0.5).to(tl.float32) / scale
    y = (s1 - 0.5).to(tl.float32)
    s2 = (ow + 0.5).to(tl.float32) / scale
    x = (s2 - 0.5).to(tl.float32)

    y0 = tl.floor(y)
    x0 = tl.floor(x)
    y1 = y0 + 1.0
    x1 = x0 + 1.0
    wy = y - y0
    wx = x - x0

    y0i = tl.where(y0 < 0, 0, tl.where(y0 >= H, H - 1, y0)).to(tl.int32)
    y1i = tl.where(y1 < 0, 0, tl.where(y1 >= H, H - 1, y1)).to(tl.int32)
    x0i = tl.where(x0 < 0, 0, tl.where(x0 >= W, W - 1, x0)).to(tl.int32)
    x1i = tl.where(x1 < 0, 0, tl.where(x1 >= W, W - 1, x1)).to(tl.int32)

    base = b * (C * H * W) + c * (H * W)
    tL = tl.load(X + base + y0i * W + x0i)
    tR = tl.load(X + base + y0i * W + x1i)
    bL = tl.load(X + base + y1i * W + x0i)
    bR = tl.load(X + base + y1i * W + x1i)

    t0 = tl.fma(wx, tR - tL, tL)
    b0 = tl.fma(wx, bR - bL, bL)
    val = tl.fma(wy, b0 - t0, t0)

    out_off = b * (C * H2 * W2) + c * (H2 * W2) + oh * W2 + ow
    res = (val == 0.0)
    tl.store(OUT + out_off, res.to(tl.uint8), mask=o < H2 * W2)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        if self.scale_factor is None:
            size = self.size
            H2, W2 = size
        else:
            sf = self.scale_factor
            if isinstance(sf, (tuple, list)):
                sfh, sfw = sf
            else:
                sfh = sfw = float(sf)
            H2 = int(round(H * sfh))
            W2 = int(round(W * sfw))

        out = torch.empty((B, C, H2, W2), device=x.device, dtype=torch.bool)
        BLOCK = 128
        n = H2 * W2
        g1 = (n + BLOCK - 1) // BLOCK
        grid = (B, C, g1)
        _interp_ln_kernel[grid](x, out, C, H, W, H2, W2, float(self.scale_factor), BLOCK_SIZE=BLOCK)
        return out
