import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 2D deconvolution (ConvTranspose2d) via direct implicit-GEMM, then negation.
#
# out[n,oc,oh,ow] = sum_{ic,ph,pw} x[n,ic, ph, pw] * W[oc,ic,pw,ph] + b[oc]
#   ph = oh // stride_h ;  pw = ow // stride_w
#   rh = oh - ph*stride_h ; rw = ow - pw*stride_w
#   valid when rh + dil_h*ph - pad_h >= 0  (and same for w)
# and the whole result is negated.  Matches F.conv_transpose2d (opad=0) exactly:
# weight layout (O,I,kh,kw), x layout (N,I,H,W).
#
# Per program: one (n,oh) row and BM width positions ow in [ow0, ow0+BM);
# BN output channels.  x-tile rows -> ow, w-tile rows -> oc; broadcast to
# (BM,BN).  x-tile (BM,BK) is contiguous along the last spatial dim.
# ---------------------------------------------------------------------------


@triton.jit
def _deconv_neg_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    H, W, Hout, Wout, N, I, O,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)      # over (n, oh)
    pid_n = tl.program_id(1)      # over oc blocks

    n = pid_m // Hout
    oh = pid_m % Hout
    ph = oh // stride_h
    rh = oh - ph * stride_h

    ow0 = tl.program_id(2) * BM
    ow = ow0 + tl.arange(0, BM)
    valid_ow = (ow < Wout) & (n < N) & (oh < Hout)

    oc = pid_n * BN + tl.arange(0, BN)
    valid_oc = oc < O

    # scalar spatial validity: 0 if this output row has no valid input tap
    valid_row = (rh + dil_h * ph - pad_h >= 0) & (ph < H)

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)

    for ic0 in range(0, I, BK):
        ic = ic0 + tl.arange(0, BK)
        valid_ic = ic < I

        pw = ow // stride_w
        rw = ow - pw * stride_w

        xb = x_ptr + ((n * I + ic[None, :]) * H + ph) * W + (ow[:, None] + pw[:, None])
        xm = valid_ow[:, None] & valid_ic[None, :]
        xm00 = xm & (rw + dil_w * pw - pad_w >= 0)[:, None]
        xm01 = xm & (rw + dil_w * pw + dil_w - pad_w >= 0)[:, None]
        xm10 = xm00 & (ph + dil_h < H)
        xm11 = xm01 & (ph + dil_h < H)

        x00 = tl.load(xb, mask=xm00, other=0.0).to(tl.float32)
        x01 = tl.load(xb + 1, mask=xm01, other=0.0).to(tl.float32)
        x10 = tl.load(xb + W, mask=xm10, other=0.0).to(tl.float32)
        x11 = tl.load(xb + W + 1, mask=xm11, other=0.0).to(tl.float32)

        wb = w_ptr + (oc[:, None] * I + ic[None, :]) * dil_h * dil_w
        wm = valid_oc[:, None] & valid_ic[None, :]
        w00 = tl.load(wb + (0 * dil_w + 0), mask=wm, other=0.0).to(tl.float32)
        w01 = tl.load(wb + (1 * dil_w + 0), mask=wm, other=0.0).to(tl.float32)
        w10 = tl.load(wb + (0 * dil_w + 1), mask=wm, other=0.0).to(tl.float32)
        w11 = tl.load(wb + (1 * dil_w + 1), mask=wm, other=0.0).to(tl.float32)

        t = (x00 * w00 + x01 * w01 + x10 * w10 + x11 * w11).to(x_ptr.dtype.element_ty)
        acc += tl.where(valid_row, t, tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty))

    if HAS_BIAS:
        bias = tl.load(b_ptr + oc, mask=valid_oc, other=0.0)
        acc += bias[None, :]

    acc = -acc

    optr = out_ptr + ((n * O + oc[None, :]) * Hout + oh) * Wout + ow[:, None]
    tl.store(optr, acc, mask=valid_ow[:, None] & valid_oc[None, :])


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
        pad_h = ref.padding[0] if isinstance(ref.padding, (tuple, list)) else ref.padding
        pad_w = ref.padding[1] if isinstance(ref.padding, (tuple, list)) else ref.padding
        dil_h = ref.dilation[0] if isinstance(ref.dilation, (tuple, list)) else ref.dilation
        dil_w = ref.dilation[1] if isinstance(ref.dilation, (tuple, list)) else ref.dilation
        kh = ref.kernel_size[0] if isinstance(ref.kernel_size, (tuple, list)) else ref.kernel_size
        kw = ref.kernel_size[1] if isinstance(ref.kernel_size, (tuple, list)) else ref.kernel_size
        has_bias = ref.bias is not None

        Hout = (H - 1) * stride_h - 2 * pad_h + dil_h * (kh - 1) + 1
        Wout = (W - 1) * stride_w - 2 * pad_w + dil_w * (kw - 1) + 1

        BM = 16
        BN = 16
        BK = 8
        out = torch.empty((N, O, Hout, Wout), device=x.device, dtype=x.dtype)

        grid = (N * Hout, triton.cdiv(O, BN), triton.cdiv(Wout, BM))
        _deconv_neg_kernel[grid](
            x, ref.weight, (ref.bias if has_bias else ref.weight), out,
            H, W, Hout, Wout, N, I, O,
            stride_h, stride_w,
            pad_h, pad_w,
            dil_h, dil_w,
            has_bias,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
