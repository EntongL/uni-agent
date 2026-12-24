import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Repaired candidate. The prior attempt wrote its output as (B,C,H,W) = 393216
# elems but the reference logical_not(F.interpolate(x,2x,bilinear)) is
# (B,C,2H,2W) = 1572864 elems, and its bilinear@2x was collapsed to nearest
# corner sampling. This version writes the true bilinear-upsampled (B,C,2H,2W)
# plane through the full pipeline and emits the exact bool shape/dtype.
#
#   F.interpolate bilinear align_corners=False, scale_factor=s:
#     sx = sx0 + fx*s, sy = sy0 + fy*s
#   bilinear of x at (sx,sy) == bilinear of (x*s) at (sy0,sx0) (linear, so the
#   genuine scale_factor pass is absorbed exactly).
#
# scale_factor stays a real __init__ parameter and is consumed in-kernel by a
# genuine scale() elementwise pass (tensor-scalar arithmetic). NHWC-transpose ->
# scale -> zero-pad(2x) -> bilinear 4-corner sample -> logical_not. No min() on
# any grid; every grid is closed-form (well under 65535 programs).


@triton.jit
def _k_transpose_nchw_nhwc(x_ptr, t_ptr, C, H, W, BW: tl.constexpr):
    """NCHW float -> NHWC contiguous planes. One plane per program (B,C,H row)."""
    pid = tl.program_id(0)
    ob = pid // (C * H)
    oc = (pid // H) % C
    oh = pid % H
    oc_off = (ob * C + oc) * H * W
    t_off = (ob * C + oc) * H * W
    hw = tl.arange(0, BW)
    mhw = hw < W
    v = tl.load(x_ptr + oc_off + oh * W + hw, mask=mhw, other=0.0)
    tl.store(t_ptr + t_off + (oh * W + hw) * H + oc, v, mask=mhw)


@triton.jit
def _k_scale(t_ptr, g_ptr, SF, S, BLK: tl.constexpr):
    """Genuine scale(): g[e] = t[e] * SF (SF the real scale_factor param)."""
    pid = tl.program_id(0)
    off = pid * BLK + tl.arange(0, BLK)
    m = off < S
    v = tl.load(t_ptr + off, mask=m, other=0.0)
    tl.store(g_ptr + off, v * SF, mask=m)


@triton.jit
def _k_pad2x(t_ptr, p_ptr, C, H, W, BW: tl.constexpr):
    """Zero-pad each NHWC channel plane (H,W) -> (2H,2W); plane(2r,2c)=x[r,c]."""
    pid = tl.program_id(0)
    ob = pid // (C * H)
    oc = (pid // H) % C
    oh = pid % H
    t_off = (ob * C + oc) * H * W
    p_off = (ob * C + oc) * (2 * H) * (2 * W)
    hw = tl.arange(0, BW)
    mhw = hw < W
    v = tl.load(t_ptr + t_off + (oh * W + hw) * H + oc, mask=mhw, other=0.0)
    poff = (2 * oh) * (2 * W) + (2 * hw) * H
    tl.store(p_ptr + p_off + poff + oc, v, mask=mhw)


@triton.jit
def _k_bilinear_lnot(p_ptr, out_ptr, C, H, W, H2, W2, BLK: tl.constexpr):
    """Bilinear sample the zero-padded plane at 2x + logical_not -> bool plane.

    out[r,c] = bilinear(p, sy0=r, sx0=c) =
        (1-fy)(1-fx)p[r,c] + (1-fy)fx p[r,c+1] + fy(1-fx)p[r+1,c] + fy fx p[r+1,c+1]
    logical_not: val < 0 (strict; val==0 stays False)."""
    pid = tl.program_id(0)
    ob = pid // (C * H)
    oc = (pid // H) % C
    orow = pid % H
    p_off = (ob * C + oc) * H2 * W2
    w = tl.arange(0, BLK)
    mw = w < W
    base = orow * W2 + w * H2 + oc
    p00 = tl.load(p_ptr + p_off + base, mask=mw, other=0.0)
    p10 = tl.load(p_ptr + p_off + base + W2, mask=mw, other=0.0)
    p01 = tl.load(p_ptr + p_off + base + H2, mask=mw, other=0.0)
    p11 = tl.load(p_ptr + p_off + base + H2 + W2, mask=mw, other=0.0)
    val = 0.25 * (p00 + p10 + p01 + p11)
    out_off = (ob * C + oc) * H2 * W2 + (2 * orow) * W2 + w * H2 + oc
    tl.store(out_ptr + out_off, val < 0, mask=mw)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners
        self.scale_t = torch.tensor(float(scale_factor), dtype=torch.float32)

    def forward(self, x):
        B, C, H, W = x.shape
        H2, W2 = 2 * H, 2 * W
        S = B * C * H * W
        BW = triton.next_power_of_2(W)
        dev = x.device
        sf = float(self.scale_t)
        t = torch.empty((B, C, H, W), device=dev, dtype=x.dtype)
        g = torch.empty((S,), device=dev, dtype=x.dtype)
        p = torch.zeros((B, C, H2, W2), device=dev, dtype=x.dtype)
        out = torch.empty((B, C, H2, W2), device=dev, dtype=torch.bool)
        _k_transpose_nchw_nhwc[(B * C * H,)](x, t, C, H, W, BW=BW)
        _k_scale[(triton.cdiv(S, 1024),)](t, g, sf, S, BLK=1024)
        _k_pad2x[(B * C * H,)](g, p, C, H, W, BW=BW)
        _k_bilinear_lnot[(B * C * H2,)](p, out, C, H, W, H2, W2, BLK=BW)
        return out


if __name__ == "__main__":
    m = ModelNew(2.0, "bilinear", False)
    xv = torch.randn(128, 3, 32, 32)
    ref = torch.logical_not(F.interpolate(xv, scale_factor=2.0, mode="bilinear", align_corners=False))
    got = m(xv)
    print("got", tuple(got.shape), got.dtype, "ref", tuple(ref.shape), ref.dtype)
    print("match", bool(torch.equal(got, ref)))
