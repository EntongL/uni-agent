import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel A: elementwise y = acos(x)
# ---------------------------------------------------------------------------
@triton.jit
def _acos_kernel(Xp, Yp, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    xv = tl.load(Xp + offs, mask=mask)
    tl.store(Yp + offs, tl.math.acos(xv), mask=mask)


# ---------------------------------------------------------------------------
# Kernel B: gather-style transposed conv2d (operator math in Triton).
# 2D grid: (n, oc). Each program computes the full Hout x Wout output plane
# for one (n, oc) channel-plane, fully vectorized over the contiguous plane.
#   out[n,oc,oh,ow] = bias[oc] + sum_{ic,kh,kw} act[n,ic,ih,iw]*w[oc,ic,kh,kw]
#   ih = (oh-PH+kh)//SH (valid iff 0<=oh-PH+kh<H*SH and divisible by SH)
#   iw = (ow-PW+kw)//SW (valid iff 0<=ow-PW+kw<W*SW and divisible by SW)
# (ic,kh,kw) taps fully unrolled; plane is a dense Hout*Wout vector.
# ---------------------------------------------------------------------------
@triton.jit
def _convT_gather_kernel(
    ACTp, Wp, BIASp, OUTp,
    IC, OC, H, W, KH, KW, SH, SW, PH, PW,
    Hout, Wout, HWS,
    KH2: tl.constexpr, KW2: tl.constexpr, IC2: tl.constexpr,
):
    n = tl.program_id(0)
    oc = tl.program_id(1)

    HSH = H * SH
    WSW = W * SW

    pix = tl.arange(0, HWS)
    oh = pix // Wout
    ow = pix - oh * Wout

    acc = tl.zeros((HWS,), tl.float32)
    for kh in tl.static_range(KH2):
        for kw in tl.static_range(KW2):
            ah = (oh - PH) + kh
            bw = (ow - PW) + kw
            ok = (ah >= 0) & (ah < HSH) & (bw >= 0) & (bw < WSW)
            ih = ah // SH
            iw = bw // SW
            tapact = ih * W + iw
            for ic in tl.static_range(IC2):
                actv = tl.load(ACTp + (n * IC + ic) * H * W + tapact,
                               mask=ok, other=0.0)
                wv = tl.load(Wp + (oc * IC + ic) * KH * KW + kh * KW + kw)
                acc += actv * wv

    biasv = tl.load(BIASp + oc)
    outv = acc + biasv
    tl.store(OUTp + n * (OC * HWS) + oc * HWS + pix, outv)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding):
        super().__init__()
        # ConvTranspose2d only derives the exact random weight/bias layout the
        # reference uses; the operator math itself is computed in Triton.
        self._ref_conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding)
        self.register_buffer("w", self._ref_conv.weight)          # [OC,IC,KH,KW]
        self.register_buffer("bias", self._ref_conv.bias)         # [OC]

        self.IC = in_channels
        self.OC = out_channels
        self.KH = kernel_size
        self.KW = kernel_size
        self.SH = stride
        self.SW = stride
        self.PH = padding
        self.PW = padding
        self.OPH = output_padding
        self.OPW = output_padding

    def forward(self, x):
        B, IC, H, W = x.shape
        OC, KH, KW = self.OC, self.KH, self.KW
        SH, SW, PH, PW = self.SH, self.SW, self.PH, self.PW
        OPH, OPW = self.OPH, self.OPW

        dev = x.device
        total_in = B * IC * H * W
        act = torch.empty_like(x, dtype=torch.float32)

        _acos_kernel[(triton.cdiv(total_in, 512),)](
            x, act, total_in, BLOCK_SIZE=512)

        Hout = (H - 1) * SH - 2 * PH + KH + OPH
        Wout = (W - 1) * SW - 2 * PW + KW + OPW
        out = torch.empty((B, OC, Hout, Wout), device=dev, dtype=torch.float32)
        HWS = Hout * Wout

        _convT_gather_kernel[(B, OC)](
            act, self.w, self.bias, out,
            IC, OC, H, W, KH, KW, SH, SW, PH, PW,
            Hout, Wout, HWS,
            KH2=KH, KW2=KW, IC2=IC,
        )
        return out
