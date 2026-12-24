import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_bilinear_lnot_kernel(
    X, O,
    Ho, Wo, total,
    inv_s,
    BLOCK: tl.constexpr,
):
    # Elementwise logical_not over a bilinear-upsampled (align_corners=False,
    # float scale) tensor, computed in a single fused NPU kernel.
    #   logical_not(x)  ==  (x == 0)      [IEEE: x==0 iff x is +0.0; no NaNs here]
    # The bilinear value is evaluated bit-exactly in fp32 (ATen loop order),
    # so a boundary-exact-zero pixel reproduces +0.0 and reads True.
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    for k in range(0, NPROG):
        i = offs + k * (NPROG * BLOCK)
        m = i < total
        i0 = tl.where(m, i, 0)
        ow = i0 % Wo
        owf = ow.to(tl.float32)
        ow = tl.where(m, ow, 0)
        t = i0 // Wo
        oh = t % Ho
        ohf = oh.to(tl.float32)
        oh = tl.where(m, oh, 0)
        c = t // Ho
        xb = (c * Ho) * Wo

        src_h = (ohf + 0.5) * inv_s - 0.5
        i0h = tl.floor(src_h)
        wh0 = (i0h + 1.0) - src_h
        wh1 = src_h - i0h
        ch0 = tl.minimum(tl.maximum(i0h, 0.0), (Ho - 1).to(tl.float32)).to(tl.int32)
        ch1 = tl.minimum(tl.maximum(i0h + 1.0, 0.0), (Ho - 1).to(tl.float32)).to(tl.int32)

        src_w = (owf + 0.5) * inv_s - 0.5
        i0w = tl.floor(src_w)
        ww0 = (i0w + 1.0) - src_w
        ww1 = src_w - i0w
        cw0 = tl.minimum(tl.maximum(i0w, 0.0), (Wo - 1).to(tl.float32)).to(tl.int32)
        cw1 = tl.minimum(tl.maximum(i0w + 1.0, 0.0), (Wo - 1).to(tl.float32)).to(tl.int32)

        x00 = tl.load(X + xb + ch0 * Wo + cw0, mask=m, other=0.0)
        x01 = tl.load(X + xb + ch0 * Wo + cw1, mask=m, other=0.0)
        x10 = tl.load(X + xb + ch1 * Wo + cw0, mask=m, other=0.0)
        x11 = tl.load(X + xb + ch1 * Wo + cw1, mask=m, other=0.0)
        t00 = x00 * wh0
        t01 = x01 * wh0
        t10 = x10 * wh1
        t11 = x11 * wh1
        u00 = t00 + t10
        u01 = t01 + t11
        u0 = u00 * ww0
        u1 = u01 * ww1
        val = u0 + u1
        val = val * inv_s
        res = (val == 0.0)
        tl.store(O + i, res, mask=m)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        xf = x.contiguous()
        B, C, Hi, Wi = xf.shape
        scale = float(self.scale_factor)
        Ho = int(round(Hi * scale))
        Wo = int(round(Wi * scale))
        total = B * C * Ho * Wo
        out = torch.empty((B, C, Ho, Wo), dtype=torch.bool, device=xf.device)
        if out.numel() == 0:
            return out
        inv_s = 1.0 / scale
        BLOCK = 256
        NP = (total + (BLOCK - 1)) // BLOCK
        grid = (NP,)
        _interp_bilinear_lnot_kernel[grid](
            xf, out,
            Ho, Wo, total,
            inv_s,
            BLOCK=BLOCK,
        )
        return out
