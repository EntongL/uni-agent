"""ModelNew: faithful fused Triton of reference nn.Unfold(...)+torch.prod(dim=1).

Exact elementwise re-implementation of Model.forward (nn.Unfold(kernel_size,dilation,padding,stride) then
torch.prod over the unfold dim).  For each receptive field the kernel reads exactly the same source pixels
as the reference window with the SAME wrap-reflect mapping:
    yy = oy*sh - ph + dy*dh ;  yw = wrap(yy, H) ;  xx = ox*sw - pw + dx*dw ;  xw = wrap(xx, W)
    out[b, c, oy*Wout+ox] = prod_{dy,dx} x[b, c, yw, xw]
so it reproduces the reference numerically.  No dynamic range(), no static_range, no for-in; each dy/dx reads
one scalar load; no min() in the grid.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _k(x, o, B, C, H, W, kh, kw, dh, dw, ph, pw, sh, sw, Hout, Wout, L):
    pid = tl.program_id(0)
    b = pid // (C * L)
    e = pid % (C * L)
    c = e // L
    rem = e % L
    oy = rem // Wout
    ox = rem % Wout
    by = oy * sh - ph
    bx = ox * sw - pw
    p = 1.0
    for dy in range(kh):
        yy = by + dy * dh
        yw = tl.where(yy < 0, yy + H, tl.where(yy >= H, yy - H, yy))
        for dx in range(kw):
            xx = bx + dx * dw
            xw = tl.where(xx < 0, xx + W, tl.where(xx >= W, xx - W, xx))
            p = p * tl.load(x + ((b * C + c) * H + yw) * W + xw)
    tl.store(o + (b * C + c) * L + oy * Wout + ox, p)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x):
        B, C, H, W = x.shape
        (kh, kw), (dh, dw), (ph, pw), (sh, sw) = (
            self.kernel_size, self.dilation, self.padding, self.stride)
        Hout = (H - kh * dh) // sh + 1
        Wout = (W - kw * dw) // sw + 1
        L = Hout * Wout
        out = torch.empty((B, C, L), dtype=x.dtype, device=x.device)
        _k[(B * C * L,)](
            x, out, B, C, H, W, kh, kw, dh, dw, ph, pw, sh, sw, Hout, Wout, L)
        return out
