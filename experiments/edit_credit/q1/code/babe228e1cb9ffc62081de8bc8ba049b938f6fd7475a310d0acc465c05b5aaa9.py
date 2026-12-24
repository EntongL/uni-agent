import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _up2x2_bilinear_cap_kernel(
    src, dst,
    n_elem,
    in_c, in_h, in_w, out_h, out_w,
    ch_stride,
    scale_h, scale_w,
    cap,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem

    # linear output index -> (b, c, oh, ow)
    ow = offs % out_w
    t = offs // out_w
    oh = t % out_h
    t = t // out_h
    c = t % in_c
    b = t // in_c

    # align_corners=False inverse map, float math
    sh = (oh.to(tl.float32) + 0.5) * scale_h - 0.5
    sw = (ow.to(tl.float32) + 0.5) * scale_w - 0.5

    i0 = tl.floor(sh).to(tl.int32)
    j0 = tl.floor(sw).to(tl.int32)
    i1 = i0 + 1
    j1 = j0 + 1
    i0 = tl.maximum(tl.minimum(i0, in_h - 1), 0)
    i1 = tl.maximum(tl.minimum(i1, in_h - 1), 0)
    j0 = tl.maximum(tl.minimum(j0, in_w - 1), 0)
    j1 = tl.maximum(tl.minimum(j1, in_w - 1), 0)

    fh = sh - tl.floor(sh)
    fw = sw - tl.floor(sw)
    fh = tl.maximum(tl.minimum(fh, 1.0), 0.0)
    fw = tl.maximum(tl.minimum(fw, 1.0), 0.0)

    plane = (b * in_c + c) * ch_stride
    a00 = tl.load(src + plane + i0 * in_w + j0, mask=mask)
    a01 = tl.load(src + plane + i0 * in_w + j1, mask=mask)
    a10 = tl.load(src + plane + i1 * in_w + j0, mask=mask)
    a11 = tl.load(src + plane + i1 * in_w + j1, mask=mask)

    top = a00 + (a01 - a00) * fw
    bot = a10 + (a11 - a10) * fw
    val = top + (bot - top) * fh
    val = tl.minimum(val, cap)

    tl.store(dst + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        B, C, H, W = x.shape
        OH, OW = self.size
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        n_elem = B * C * OH * OW
        BLOCK = 256
        grid = (triton.cdiv(n_elem, BLOCK),)
        _up2x2_bilinear_cap_kernel[grid](
            x, out,
            n_elem,
            C, H, W, OH, OW,
            H * W,
            float(H) / float(OH),
            float(W) / float(OW),
            0.5,
            BLOCK=BLOCK,
        )
        return out
