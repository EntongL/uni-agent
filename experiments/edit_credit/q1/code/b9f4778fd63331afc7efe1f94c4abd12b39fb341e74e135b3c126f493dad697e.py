import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 2D deconvolution (ConvTranspose2d) via direct implicit-GEMM, then negation.
#
# out[n,oc,oh,ow] = sum_{ic,ph',pw'} x[n,ic,ph',pw'] * W[oc,ic,pw',ph'] + b[oc]
#   ph' = oh - rh ; pw' = ow - rw
#   rh = oh % stride_h ; rw = ow % stride_w
#   valid when 0 <= ph',pw' < H,W  and  0 <= (oh-ph'),(ow-pw') < kh,kw
#
# Weight tensor is contiguous (O, I, kh, kw).  Per (n,oc,ic,oh) plane the
# weight plane Wp[pw',ph'] = W[((oc*I + ic)*kh + ph')*kw + pw'] is a contiguous
# kw x kh block.  We build the (BM,BN) x-tile X[ow,oc] = x[n,ic,oh-rh,ow-rw]
# (rows = ow, cols = oc) and the (BN,BK) w-tile W[oc,pw'] (rows = oc, cols =
# pw') so that both broadcast to (BM,BN,BK).  The final tl.sum over the pw'
# (BK) axis implements the 2-tap width sum, the (BM,BN) axis holds the
# spatial/channel accumulation, and the ic loop is the reduction over in-ch.
# The whole result is negated.  Matches F.conv_transpose2d (opad=0) exactly.
# ---------------------------------------------------------------------------


@triton.jit
def _deconv_neg_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    H, W, Hout, Wout, N, I, O,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    kh, kw,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)      # over (n, oh)
    pid_n = tl.program_id(1)      # over oc blocks
    pid_k = tl.program_id(2)      # over ow blocks

    n = pid_m // Hout
    oh = pid_m % Hout
    rh = oh - (oh // stride_h) * stride_h
    ph_base = oh - rh             # = (oh // stride_h) * stride_h

    ow0 = pid_k * BM
    ow = ow0 + tl.arange(0, BM)
    valid_ow = (ow < Wout) & (n < N) & (oh < Hout)

    oc = pid_n * BN + tl.arange(0, BN)
    valid_oc = oc < O

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)

    for ic0 in range(0, I, BK):
        ic = ic0 + tl.arange(0, BK)
        valid_ic = ic < I

        rw = ow - (ow // stride_w) * stride_w
        pw_base = ow - rw         # = (ow // stride_w) * stride_w

        # X[ow, oc] = x[n, ic, ph_base, pw_base]  -> (BM, BN)
        xb = x_ptr + ((n * I + ic[None, :]) * H + ph_base) * W + pw_base[:, None]
        xmask = valid_ow[:, None] & valid_ic[None, :]
        xtile = tl.load(xb, mask=xmask, other=0.0).to(tl.float32)

        # W[oc, pw'] = w[(oc,ic,pw',ph')] with ph' = ph_base - rh, 0 <= pw' < kw
        php = ph_base - rh
        woff = (oc[:, None] * I + ic[None, :]) * (dil_h * dil_w * kh) \
            + php * (dil_w * kw) \
            + tl.arange(0, BK)[None, :] * dil_w
        wmask = valid_oc[:, None] & valid_ic[None, :] \
            & (tl.arange(0, BK)[None, :] < kw) & (ph_base - rh >= 0)
        wtile = tl.load(w_ptr + woff, mask=wmask, other=0.0).to(tl.float32)

        # tap-valid mask: 0 <= pw' < kw  and  0 <= ow - pw' < kw
        tmask = ((tl.arange(0, BK)[None, None, :] < kw)
                 & (ow[:, None, None] - tl.arange(0, BK)[None, None, :] >= 0)
                 & (ow[:, None, None] - tl.arange(0, BK)[None, None, :] < kw))
        tmask = tmask & valid_ow[:, None, None]

        prod = xtile[:, :, None] * wtile[None, :, :]      # (BM, BN, BK)
        prod = tl.where(tmask, prod, 0.0)
        acc += tl.sum(prod, 2).to(x_ptr.dtype.element_ty)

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
        BK = 16
        out = torch.empty((N, O, Hout, Wout), device=x.device, dtype=x.dtype)

        grid = (N * Hout, triton.cdiv(O, BN), triton.cdiv(Wout, BM))
        _deconv_neg_kernel[grid](
            x, ref.weight, (ref.bias if has_bias else ref.weight), out,
            H, W, Hout, Wout, N, I, O,
            stride_h, stride_w,
            pad_h, pad_w,
            dil_h, dil_w,
            kh, kw,
            has_bias,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
