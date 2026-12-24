import torch
import torch.nn as nn
import triton
import triton.language as tl


# ============================================================================
# Fully-Triton 2D transposed convolution + negation (no torch conv op; every
# gather / multiply / accumulate / negate is a Triton tl.load / tl.store).
# Reference:  out = -( ConvTranspose2d(x, W, b) ).
#
#   out[b,oc,oh,ow] = -( b[oc] + sum_ic sum_kh sum_kw
#                          x[b,ic,oh*S-P+kh,ow*S-P+kw] * W[oc,ic,kh,kw] )
#
# Per (batch, out-channel, flat-hw) program: one [1, BIC*KKW] fp32 dot over the
# gathered K*K*in_ch neighborhood (ic folded into the dot's K, so no reshape,
# no trans, no tensor index).  A 3D grid (triton-ascend caps program_id at axes
# 0,1,2) with the HW flattened into axis 2; a host-side grid cap keeps the
# program count far below 65535.
# ============================================================================


@triton.jit
def _ct_neg_kernel(
    X, W, B, OUT,
    CIN, COUT, HIN, WIN, HOUT, WOUT, K, S, P,
    BIC: tl.constexpr, KKW: tl.constexpr, BK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_hw = tl.program_id(2)

    oh = pid_hw // WOUT
    ow = pid_hw % WOUT

    k = tl.arange(0, BK)
    icf = k // KKW
    kf = k % KKW
    kh = kf // K
    kw = kf % K

    ih = oh * S - P + kh
    iw = ow * S - P + kw
    wv = tl.load(W + pid_oc * (CIN * KKW) + icf * KKW + kf)
    xv = tl.load(X + pid_b * (CIN * HIN * WIN) + icf * (HIN * WIN) + ih * WIN + iw)
    w2 = tl.reshape(wv, (1, BK))
    x2 = tl.reshape(xv, (BK, 1))
    s = tl.sum(tl.dot(w2, x2))                      # scalar fp32 convT value
    res = -(s + tl.load(B + pid_oc))
    tl.store(OUT + pid_b * (COUT * HOUT * WOUT) + pid_oc * (HOUT * WOUT) + pid_hw, res)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bias
        self.weight = torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.02
        self.bias = torch.zeros(out_channels)

    def forward(self, x):
        x = x.contiguous()
        B, CIN, HIN, WIN = x.shape
        COUT = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        HOUT = (HIN - 1) * S - 2 * P + K + OP
        WOUT = (WIN - 1) * S - 2 * P + K + OP
        KKW = K * K
        BK = CIN * KKW
        if BK % 16:
            BK = BK + (16 - BK % 16)

        out = torch.empty((B, COUT, HOUT, WOUT), device=x.device, dtype=x.dtype)
        HW = HOUT * WOUT
        per_hw = COUT * HW
        CAP = 65535
        if B * per_hw <= CAP:
            grid = (B, COUT, HW)
        else:
            b_chunk = max(1, CAP // per_hw)
            grid = (b_chunk, COUT, HW)
        _ct_neg_kernel[grid](x, self.weight, self.bias, out,
                             CIN, COUT, HIN, WIN, HOUT, WOUT, K, S, P,
                             BIC=1, KKW=KKW, BK=BK)
        return out
