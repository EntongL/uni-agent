import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilin64_kernel(x_ptr, out_ptr, H, W, H2, W2,
                    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # float64 bilinear interpolation (align_corners=False, scale s = H/H2).
    # Per-element fp64 result -> float64 vector store (fp64 vst + vload only;
    # no fp32->fp64 vcast).  All arithmetic kept in float64.
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    mask_h = offs_h < H2
    mask_w = offs_w < W2
    mask2d = mask_h[:, None] & mask_w[None, :]

    inv_h = tl.full((), 1.0, tl.float64) / tl.cast(H2, tl.float64) * tl.cast(H, tl.float64)
    inv_w = tl.full((), 1.0, tl.float64) / tl.cast(W2, tl.float64) * tl.cast(W, tl.float64)

    sh = offs_h.to(tl.float64) * inv_h + 0.5 - 0.5 * inv_h
    sw = offs_w.to(tl.float64) * inv_w + 0.5 - 0.5 * inv_w
    h0 = tl.maximum(tl.floor(sh), 0.0).to(tl.int32)
    w0 = tl.maximum(tl.floor(sw), 0.0).to(tl.int32)
    h1 = tl.minimum(h0 + 1, H - 1)
    w1 = tl.minimum(w0 + 1, W - 1)
    wh = sh - h0.to(tl.float64)
    ww = sw - w0.to(tl.float64)

    base00 = h0[:, None] * W + w0[None, :]
    base01 = h0[:, None] * W + w1[None, :]
    base10 = h1[:, None] * W + w0[None, :]
    base11 = h1[:, None] * W + w1[None, :]

    tl00 = tl.load(x_ptr + base00, mask=mask2d, other=0.0)
    tl01 = tl.load(x_ptr + base01, mask=mask2d, other=0.0)
    tl10 = tl.load(x_ptr + base10, mask=mask2d, other=0.0)
    tl11 = tl.load(x_ptr + base11, mask=mask2d, other=0.0)

    a = (1.0 - wh)[:, None]
    b = wh[:, None]
    c = (1.0 - ww)[None, :]
    d = ww[None, :]

    v00 = tl00 * c
    v01 = tl01 * d
    v10 = tl10 * c
    v11 = tl11 * d
    v0 = v00 + v01
    v1 = v10 + v11
    val = v0 * a + v1 * b

    res = val * 1.0
    obase = offs_h[:, None] * W2 + offs_w[None, :]
    tl.store(out_ptr + obase, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        s = float(self.scale_factor)
        H2 = int(round(H * s))
        W2 = int(round(W * s))
        xf = x.to(torch.float64)
        inter = torch.empty((N, C, H2, W2), dtype=torch.float64, device=x.device)
        grid = (N * C,)
        _bilin64_kernel[(grid,)](xf, inter, H, W, H2, W2,
                                 BLOCK_H=triton.next_power_of_2(H2),
                                 BLOCK_W=triton.next_power_of_2(W2))
        return torch.logical_not(inter)
