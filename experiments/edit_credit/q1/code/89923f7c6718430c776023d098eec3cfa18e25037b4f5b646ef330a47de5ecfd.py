import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_min_kernel(
    x_ptr, out_ptr,
    B, C, H, W, OH, OW,
    scale_h, scale_w,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n_w = OW // BLOCK_W
    n_h = OH // BLOCK_H
    n_cw = n_w * n_h
    n_ch = C * n_cw
    b = pid // n_ch
    rem = pid % n_ch
    c = rem // n_cw
    rem2 = rem % n_cw
    h0 = (rem2 // n_w) * BLOCK_H
    w0 = (rem2 % n_w) * BLOCK_W

    oh = h0 + tl.arange(0, BLOCK_H)
    ow = w0 + tl.arange(0, BLOCK_W)

    # align_corners=False inverse mapping, using float scales
    src_h = (oh + 0.5) * scale_h - 0.5
    src_w = (ow + 0.5) * scale_w - 0.5

    # unclamped floor for weight computation
    h0f = tl.floor(src_h)
    w0f = tl.floor(src_w)

    # clamped integer indices for safe loads
    h0i = tl.maximum(tl.minimum(h0f.to(tl.int32), H - 1), 0)
    w0i = tl.maximum(tl.minimum(w0f.to(tl.int32), W - 1), 0)
    h1i = tl.maximum(tl.minimum((h0f + 1).to(tl.int32), H - 1), 0)
    w1i = tl.maximum(tl.minimum((w0f + 1).to(tl.int32), W - 1), 0)

    # weights from unclamped floor (clamped to [0,1] for border safety)
    wh = src_h - h0f
    ww = src_w - w0f
    wh = tl.maximum(tl.minimum(wh, 1.0), 0.0)
    ww = tl.maximum(tl.minimum(ww, 1.0), 0.0)

    base = x_ptr + (b * C + c) * H * W
    p00 = tl.load(base + h0i[:, None] * W + w0i[None, :])
    p01 = tl.load(base + h0i[:, None] * W + w1i[None, :])
    p10 = tl.load(base + h1i[:, None] * W + w0i[None, :])
    p11 = tl.load(base + h1i[:, None] * W + w1i[None, :])

    top = p00 * (1.0 - ww[None, :]) + p01 * ww[None, :]
    bot = p10 * (1.0 - ww[None, :]) + p11 * ww[None, :]
    val = top * (1.0 - wh[:, None]) + bot * wh[:, None]
    val = tl.minimum(val, 0.5)

    obase = out_ptr + (b * C + c) * OH * OW
    tl.store(obase + oh[:, None] * OW + ow[None, :], val)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        B, C, H, W = x.shape
        OH, OW = self.size
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        BLOCK_H = 8
        BLOCK_W = 8
        grid = (B * C * (OH // BLOCK_H) * (OW // BLOCK_W),)
        scale_h = float(H) / float(OH)
        scale_w = float(W) / float(OW)
        _bilinear_min_kernel[grid](
            x, out, B, C, H, W, OH, OW,
            scale_h, scale_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
