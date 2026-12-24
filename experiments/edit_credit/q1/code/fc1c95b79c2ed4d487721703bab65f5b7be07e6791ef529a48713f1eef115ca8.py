import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cvt2d_neg_kernel(
    Xp, Wp, Bp, Op,
    OC: tl.constexpr, IC: tl.constexpr,
    IH: tl.constexpr, IW: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    KSIZE: tl.constexpr,
    STRIDE: tl.constexpr, PAD: tl.constexpr,
    BT: tl.constexpr, BOC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_oc = tl.program_id(2)

    t = pid_t * BT + tl.arange(0, BT)
    valid_t = t < (OH * OW)

    # per-tile output spatial index
    oh = t // OW
    ow = t - oh * OW
    ih0 = oh * STRIDE - PAD
    iw0 = ow * STRIDE - PAD

    ic = tl.arange(0, IC)
    ocs = pid_oc * BOC + tl.arange(0, BOC)
    kh = tl.arange(0, KSIZE)
    kw = tl.arange(0, KSIZE)

    # X tile [IC, BT, KH, KW]: ih2 = ih0 - kw, iw2 = iw0 - kh
    xic = ic[:, None, None, None]
    xih = (ih0[None, :, None, None] - kw[None, None, None, :])
    xiw = (iw0[None, :, None, None] - kh[None, None, :, None])
    xinb = (xih >= 0) & (xih < IH) & (xiw >= 0) & (xiw < IW)
    xoff = ((pid_n * IC + xic) * IH + xih * IW + xiw)
    xp = tl.load(Xp + xoff, mask=xinb, other=0.0)  # fp32, [IC, BT, KH, KW]

    # W tile [BOC, IC, KH, KW]: W[oc, ic, kh, kw] (stride1 = contiguous)
    boc = tl.arange(0, BOC)
    wp = tl.load(Wp + (ocs[:, None, None, None] * IC + ic[None, :, None, None])
                 * KSIZE * KSIZE
                 + kh[None, None, :, None] * KSIZE
                 + kw[None, None, None, :])

    # conv = W[oc,ic,kh,kw] * x[ic, ih0-kw, iw0-kh], summed over ic/kh/kw
    #   -> out[n, oc, oh, ow] = bias[oc] + conv, then negated.
    prod = xp.to(wp.dtype) * wp
    s_ic = tl.sum(prod, axis=1)   # [BOC, BT, KH, KW]
    s_kh = tl.sum(s_ic, axis=2)   # [BOC, BT, KW]
    conv = tl.sum(s_kh, axis=2)   # [BOC, BT]

    b = tl.load(Bp + ocs)         # [BOC]
    outv = -(conv + b[:, None])   # [BOC, BT]

    optr = Op + (pid_n * OC + ocs[:, None]) * (OH * OW) + t[None, :]
    tl.store(optr, outv, mask=valid_t[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias_param = nn.Parameter(torch.empty(out_channels))
        self._init_weights()

    def _init_weights(self):
        import math
        bound = math.sqrt(1.0 / (self.in_channels * self.kernel_size * self.kernel_size))
        with torch.no_grad():
            self.weight.uniform_(-bound, bound)
            self.bias_param.zero_()

    def forward(self, x):
        N, IC, IH, IW = x.shape
        OC = self.out_channels
        KSIZE = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        OH = (IH - 1) * S - 2 * P + KSIZE + OP
        OW = (IW - 1) * S - 2 * P + KSIZE + OP

        x = x.contiguous()
        w = self.weight.contiguous()
        b = self.bias_param.contiguous()
        out = torch.empty((N, OC, OH, OW), dtype=x.dtype, device=x.device)

        BT = 32
        BOC = max(1, 64 // IC)
        grid = (N, triton.cdiv(OH * OW, BT), triton.cdiv(OC, BOC))
        _cvt2d_neg_kernel[grid](
            x, w, b, out,
            OC, IC, IH, IW, OH, OW,
            KSIZE, S, P,
            BT, BOC,
        )
        return out
