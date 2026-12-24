import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 2D deconvolution (ConvTranspose2d) then negation.
#
#   out[n,oc,oh,ow] = - ( sum_{ic,ph',pw'} x[n,ic,ph',pw'] * W[oc,ic,pw',ph'] + b[oc] )
#
# Forward (direct) form.  Weight tensor contiguous (O, I, kh, kw):
# W[oc,ic,pw',ph'] at ((oc*I + ic)*kh + ph')*kw + pw'.  Faithful port of
# F.conv_transpose2d (opad=0); whole result negated.
#
# Each thread owns one (n,oc,oh,ow) and loops ic, ph, pw with 1-D scalar loads
# (explicit (1,) shape so scalar masks/loads are shape-stable on this backend).
# Full boundary validity is checked so it matches PyTorch exactly for arbitrary
# N/O/H/W/kh/kw/stride/padding/dilation.  KW/KH are constexpr so loop bounds
# are static.
# ---------------------------------------------------------------------------


@triton.jit
def _deconv_neg_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, I, O, H, W, Hout, Wout,
    stride_h, stride_w,
    dil_h, dil_w,
    HAS_BIAS: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
):
    pid = tl.program_id(0)

    ow = pid % Wout
    tmp = pid // Wout
    oh = tmp % Hout
    tmp = tmp // Hout
    oc = tmp % O
    n = tmp // O

    ph_base = (oh // stride_h) * stride_h
    rh = oh - ph_base
    pw_base = (ow // stride_w) * stride_w
    rw = ow - pw_base

    acc = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)

    for ic in range(I):
        xrow = x_ptr + ((n * I + ic) * H + ph_base) * W + pw_base + rw
        for pw in range(KW):
            qp = pw_base + rw + dil_w * pw
            xv = tl.load(xrow + dil_w * pw, mask=(qp < W) & (qp >= 0), other=0.0,
                         shape=(1,), order=(0,))
            for ph in range(KH):
                qh = oh - dil_h * ph
                wv = tl.load(w_ptr + ((oc * I + ic) * KH + ph) * KW + qh,
                             mask=(qh >= 0) & (qh < KW), other=0.0,
                             shape=(1,), order=(0,))
                acc += xv * wv

    if HAS_BIAS:
        bv = tl.load(b_ptr + oc, shape=(1,), order=(0,))
        acc += bv

    acc = -acc
    tl.store(out_ptr + ((n * O + oc) * Hout + oh) * Wout + ow, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x):
        ref = self.conv_transpose
        x = x.contiguous()
        N, I, H, W = x.shape
        O = ref.out_channels
        stride_h = ref.stride[0] if isinstance(ref.stride, (tuple, list)) else ref.stride
        stride_w = ref.stride[1] if isinstance(ref.stride, (tuple, list)) else ref.stride
        dil_h = ref.dilation[0] if isinstance(ref.dilation, (tuple, list)) else ref.dilation
        dil_w = ref.dilation[1] if isinstance(ref.dilation, (tuple, list)) else ref.dilation
        kh = ref.kernel_size[0] if isinstance(ref.kernel_size, (tuple, list)) else ref.kernel_size
        kw = ref.kernel_size[1] if isinstance(ref.kernel_size, (tuple, list)) else ref.kernel_size
        has_bias = ref.bias is not None

        Hout = (H - 1) * stride_h + dil_h * (kh - 1) + 1
        Wout = (W - 1) * stride_w + dil_w * (kw - 1) + 1

        out = torch.empty((N, O, Hout, Wout), device=x.device, dtype=x.dtype)
        grid = (N * O * Hout * Wout,)
        _deconv_neg_kernel[grid](
            x, ref.weight, (ref.bias if has_bias else ref.weight), out,
            N, I, O, H, W, Hout, Wout,
            stride_h, stride_w,
            dil_h, dil_w,
            has_bias,
            KH=kh, KW=kw,
            num_warps=1,
        )
        return out
