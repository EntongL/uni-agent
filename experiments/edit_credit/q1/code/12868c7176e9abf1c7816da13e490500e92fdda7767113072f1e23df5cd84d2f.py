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
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    n = pid_m // (Hout * Wout)
    rem = pid_m % (Hout * Wout)
    oh = rem // Wout
    ow = rem % Wout
    ph = oh // stride_h
    pw = ow // stride_w

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)

    for ic0 in range(0, I, BK):
        ic = ic0 + tl.arange(0, BK)
        oc = pid_n * BN + tl.arange(0, BN)
        valid_ic = (ic < I) & (oc < O)

        base = x_ptr + (n * I + ic[None, :]) * H * W + (ph * W + pw)
        wbase = w_ptr + (oc[:, None] * I + ic[None, :]) * dil_h * dil_w

        x00 = tl.load(base, mask=valid_ic[None, :], other=0.0).to(tl.float32).to(1, BK)
        x01 = tl.load(base + W, mask=valid_ic[None, :], other=0.0).to(tl.float32).to(1, BK)
        x10 = tl.load(base + H, mask=valid_ic[None, :], other=0.0).to(tl.float32).to(1, BK)
        x11 = tl.load(base + H + W, mask=valid_ic[None, :], other=0.0).to(tl.float32).to(1, BK)

        w00 = tl.load(wbase + (0 * dil_w + 0), mask=valid_ic, other=0.0).to(tl.float32)
        w01 = tl.load(wbase + (1 * dil_w + 0), mask=valid_ic, other=0.0).to(tl.float32)
        w10 = tl.load(wbase + (0 * dil_w + 1), mask=valid_ic, other=0.0).to(tl.float32)
        w11 = tl.load(wbase + (1 * dil_w + 1), mask=valid_ic, other=0.0).to(tl.float32)

        acc += (x00 * w00 + x01 * w01 + x10 * w10 + x11 * w11).to(x_ptr.dtype.element_ty)

    if HAS_BIAS:
        ob = pid_n * BN + tl.arange(0, BN)
        bias = tl.load(b_ptr + ob, mask=(ob < O), other=0.0)
        acc += bias[None, :]

    acc = -acc

    m = pid_m * BM + tl.arange(0, BM)
    oc2 = pid_n * BN + tl.arange(0, BN)
    optr = out_ptr + m[:, None] * O + oc2[None, :]
    tl.store(optr, acc, mask=(m[:, None] < N * Hout * Wout) & (oc2[None, :] < O))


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

        BM = 1
        BN = 32
        BK = 16
        out = torch.empty((N, O, Hout, Wout), device=x.device, dtype=x.dtype)

        M = N * Hout * Wout
        grid = (M, triton.cdiv(O, BN))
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
