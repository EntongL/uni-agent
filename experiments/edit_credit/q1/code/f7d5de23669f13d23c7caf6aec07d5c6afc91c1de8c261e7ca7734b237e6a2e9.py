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
    STRIDE: tl.constexpr, PAD: tl.constexpr, OPAD: tl.constexpr,
    BT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_t = tl.program_id(1)

    t = pid_t * BT + tl.arange(0, BT)
    valid_t = t < (OH * OW)

    oh = t // OW
    ow = t - oh * OW

    ih = oh * STRIDE - PAD
    iw = ow * STRIDE - OPAD

    ic = tl.arange(0, IC)
    oc = tl.arange(0, OC)
    kh = tl.arange(0, KSIZE)
    kw = tl.arange(0, KSIZE)

    # X tile: [BT, IC, KSIZE, KSIZE]; ih2 = ih - kw, iw2 = iw - kh
    xih = (ih[:, None, None, None] - kw[None, None, None, :])
    xiw = (iw[:, None, None, None] - kh[None, None, None, :])
    xic = ic[None, :, None, None]
    xinb = (xih >= 0) & (xih < IH) & (xiw >= 0) & (xiw < IW)
    xoff = ((pid_n * IC + xic) * IH + xih * IW + xiw)
    xp = tl.load(Xp + xoff, mask=xinb, other=0.0)

    # W slice [IC, KSIZE, KSIZE]
    wic = ic[None, :, None, None]
    wkh = kh[None, None, :, None]
    wkw = kw[None, None, None, :]
    wp = tl.load(Wp + (wkh * KSIZE + wkw) * IC + wic)

    prod = xp.to(wp.dtype) * wp
    s_ic = tl.sum(prod, axis=1)
    s_kh = tl.sum(s_ic, axis=2)
    s_kw = tl.sum(s_kh, axis=3)
    s_t = tl.sum(s_kw, axis=0)

    # per-output bias gathered from scalar vector via tl.where (no 2D mix)
    b = tl.load(Bp + oc)
    bias_t = tl.sum(tl.where(oc[None, :] == t[:, None], b[None, :], 0.0), axis=1)
    outv = -(s_t + bias_t)

    optr = Op + (pid_n * OC + oc[:, None]) * (OH * OW) + t[None, :]
    tl.store(optr, outv[None, :], mask=valid_t[None, :])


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
        grid = (N, triton.cdiv(OH * OW, BT))
        _cvt2d_neg_kernel[grid](
            x, w, b, out,
            OC, IC, IH, IW, OH, OW,
            KSIZE, S, P, OP,
            BT,
        )
        return out
