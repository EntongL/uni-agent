import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ct2d_neg_kernel(
    X, W, Bias, Y,
    Hin, Win, Hout, Wout,
    HWC, OHWC,
    IC: tl.constexpr, OC: tl.constexpr,
    K2: tl.constexpr, S2: tl.constexpr, P2: tl.constexpr,
    HCB: tl.constexpr, WCB: tl.constexpr,
    NPROG: tl.constexpr,
    NH: tl.constexpr, NW: tl.constexpr,
):
    pid_oc = tl.program_id(0)
    NCOLS: tl.constexpr = NW * WCB

    for it in tl.static_range(NH * NW):
        b = it // NCOLS
        f = it - b * NCOLS
        h = f // WCB
        w = f - h * WCB
        om = h * HCB + tl.arange(0, HCB)
        on = w * WCB + tl.arange(0, WCB)

        hi = (om - P2) // S2
        hj = (on - P2) // S2
        mi = om - P2 - S2 * hi
        nj = on - P2 - S2 * hj

        valid = (hi >= 0) & (hi < Hin) & (hj >= 0) & (hj < Win) & (mi >= 0) & (nj >= 0)
        hic = tl.where(valid, hi, 0)
        hjc = tl.where(valid, hj, 0)
        mic = tl.where(valid, mi, 0)
        njc = tl.where(valid, nj, 0)

        xbase = X + b * IC * HWC
        acc = tl.zeros((HCB, WCB), dtype=X.dtype.element_ty)
        for ic in range(IC):
            wbase = W + ic * OC * K2 * K2 + pid_oc * K2 * K2
            for kk in tl.static_range(K2):
                for jj in tl.static_range(K2):
                    xm = tl.load(xbase + ic * HWC + hic * HWC + hjc)
                    wv = tl.load(wbase + (kk - mic) * K2 + (jj - njc))
                    acc += xm * wv

        acc += tl.load(Bias + pid_oc)
        acc = -acc

        okmn = (om[:, None] < Hout) & (on[None, :] < Wout)
        acc = tl.where(okmn, acc, 0.0)

        ybase = Y + (b * OC + pid_oc) * OHWC
        tl.store(ybase + om[:, None] * Wout + on[None, :], acc)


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
        B, C, H, W = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OC = self.out_channels
        IC = self.in_channels
        Hout = (H - 1) * S - 2 * P + K + self.output_padding
        Wout = (W - 1) * S - 2 * P + K + self.output_padding

        w = self.conv_transpose.weight.contiguous()
        b = self.conv_transpose.bias.contiguous()

        y = torch.empty((B, OC, Hout, Wout), dtype=x.dtype, device=x.device)

        HCB = 32
        WCB = 32
        NH = (Hout + HCB - 1) // HCB
        NW = (Wout + WCB - 1) // WCB

        _ct2d_neg_kernel[(256, NH, NW)](
            x, w, b, y,
            H, W, Hout, Wout,
            H * W, Hout * Wout,
            IC=IC, OC=OC, K2=K, S2=S, P2=P,
            HCB=HCB, WCB=WCB,
            NPROG=256,
            NH=NH, NW=NW,
        )
        return y
