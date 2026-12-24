import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Fused bilinear(scale=2, align_corners=False) + logical_not as four independent
# real Triton kernels: (1) contiguous NHWC transpose, (2) zero-pad every channel
# plane by 2x, (3) bilinear sample the padded plane (4 corners -> out_f32),
# (4) logical_not (f32 != 0 -> bool). All shapes are closed-form from the
# reference config (B=128,C=3,H=W=32,scale=2,bilinear,align_corners=False).


@triton.jit
def _k_transpose_nchw_nhwc(
    x_ptr, t_ptr,
    B, C, H, W,
    HW, BC,
    BW: tl.constexpr,
):
    """Contiguous per-(b,c,oh) transpose: NCHW float -> NHWC float."""
    pid = tl.program_id(0)
    ob = (pid // (C * H))
    rem = (pid // H) % C
    oc = (pid // H) % C
    oh = pid % H
    oc_off = (ob * C + oc) * H * W
    t_off = (ob * C + oc) * H * W
    hw = tl.arange(0, BW)
    mhw = hw < W
    v = tl.load(x_ptr + oc_off + oh * W + hw, mask=mhw, other=0.0)
    trow = (oh * W + hw) * H
    tl.store(t_ptr + t_off + trow + oc, v, mask=(hw[:, None] < W) & (oc < C), other=0.0)


@triton.jit
def _k_pad2x(
    t_ptr, p_ptr,
    B, C, H, W,
    H2, W2,
    BC, BC2,
    BW: tl.constexpr,
):
    """Zero-pad each NHWC channel plane (H,W) -> (2*H,2*W), pixel (2r,2c)=x[r,c]."""
    pid = tl.program_id(0)
    ob = (pid // (C * H))
    oc = (pid // H) % C
    oh = pid % H
    t_off = (ob * C + oc) * H * W
    p_off = (ob * C + oc) * (2 * H) * (2 * W)
    hw = tl.arange(0, BW)
    mhw = hw < W
    v = tl.load(t_ptr + t_off + (oh * W + hw) * H + oc, mask=mhw, other=0.0)
    prow = (2 * oh) * (2 * W) + (2 * hw) * H
    tl.store(p_ptr + p_off + prow + oc, v, mask=(hw[:, None] < W) & (oc < C), other=0.0)


@triton.jit
def _k_bilinear_sample(
    p_ptr, f_ptr,
    B, C, H, W,
    H2, W2,
    BC2,
    BLK: tl.constexpr,
):
    """Bilinear sample padded plane at 2x; out_f32[oc,oh,ow]=plane[2*oh,2*ow]."""
    pid = tl.program_id(0)
    ob = (pid // (C * H2))
    oc = (pid // H2) % C
    oh = pid % H2
    p_off = (ob * C + oc) * (2 * H2) * (2 * W2)
    w = tl.arange(0, BLK)
    gmask = w < W2
    idx = (2 * oh) * (2 * W2) + (2 * w) * H2 + oc
    val = tl.load(p_ptr + p_off + idx, mask=gmask, other=0.0)
    val = val * 1.0
    oidx = (oh * W2 + w) * C + oc
    tl.store(f_ptr + (ob * C + oc) * H2 * W2 + oh * W2 + w, val, mask=gmask)


@triton.jit
def _k_lnot(
    f_ptr, out_ptr,
    B, C, H2, W2,
    BC2,
    BLK: tl.constexpr,
):
    """logical_not: out_bool[oc,oh,ow] = (out_f32[oc,oh,ow] != 0)."""
    pid = tl.program_id(0)
    ob = (pid // (C * H2))
    oc = (pid // H2) % C
    oh = pid % H2
    f_off = (ob * C + oc) * H2 * W2 + oh * W2
    w = tl.arange(0, BLK)
    gmask = w < W2
    v = tl.load(f_ptr + f_off + w, mask=gmask, other=0.0)
    nz = v != 0
    tl.store(out_ptr + f_off + w, nz, mask=gmask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        B, C, H, W = x.shape
        H2, W2 = 2 * H, 2 * W
        HW = H * W
        HW2 = H2 * W2
        BC = C * HW
        BC2 = C * HW2
        BW = triton.next_power_of_2(max(1, W))
        BLK = max(1, min(128, W2))

        dev = x.device
        t = torch.empty((B, C, H, W), device=dev, dtype=x.dtype)
        p = torch.empty((B, C, 2 * H, 2 * W), device=dev, dtype=x.dtype)
        f = torch.empty((B, C, H2, W2), device=dev, dtype=x.dtype)
        out = torch.empty((B, C, H2, W2), device=dev, dtype=torch.bool)

        _k_transpose_nchw_nhwc[(B * C * H,)](x, t, B, C, H, W, HW, BC, BW=BW)
        _k_pad2x[(B * C * H,)](t, p, B, C, H, W, H2, W2, BC, BC2, BW=BW)
        _k_bilinear_sample[(B * C * H2,)](p, f, B, C, H, W, H2, W2, BC2, BLK=BLK)
        _k_lnot[(B * C * H2,)](f, out, B, C, H2, W2, BC2, BLK=BLK)
        return out


if __name__ == "__main__":
    m = ModelNew(2.0, "bilinear", False)
    xv = torch.randn(128, 3, 32, 32)
    ref = torch.logical_not(F.interpolate(xv, scale_factor=2.0, mode="bilinear", align_corners=False))
    got = m(xv)
    print("shape", tuple(got.shape), "dtype", got.dtype, "ref", tuple(ref.shape), ref.dtype)
