import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ct_neg_kernel(
    X, W, B, OUT,
    H, Wd, OH, OW,
    CIN_T: tl.constexpr, COUT_T: tl.constexpr,
    K_T: tl.constexpr, P_T: tl.constexpr,
    BCIN: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    pid_oh = pid0 % OH
    pid_ow = (pid0 // OH) % OW
    pid_b = pid0 // (OH * OW)
    pid_co = pid1

    cin = tl.arange(0, BCIN)
    HWd = H * Wd
    OHOW = OH * OW
    Wco = COUT_T * K_T * K_T
    WCIN = K_T * K_T

    xb = pid_b.to(tl.int64) * HWd
    wbase = pid_co.to(tl.int64) * Wco
    obase = (pid_b.to(tl.int64) * COUT_T + pid_co) * OHOW + pid_oh * OW + pid_ow

    acc = tl.zeros((), dtype=X.dtype.element_ty)

    for kh in tl.static_range(K_T):
        for kw in tl.static_range(K_T):
            in_h = pid_oh - (kh - P_T)
            in_w = pid_ow - (kw - P_T)
            vin = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < Wd)
            if vin:
                xo = xb + in_h * Wd + in_w
                wo = wbase + (kh * K_T + kw)
                for cb in tl.static_range(CIN_T // BCIN):
                    c0 = cb * BCIN
                    xg = tl.load(X + xo + (c0 + cin) * HWd)
                    wg = tl.load(W + wo + (c0 + cin) * WCIN)
                    acc += tl.sum(xg * wg)

    bias = tl.load(B + pid_co)
    res = -(acc + bias)
    tl.store(OUT + obase, res)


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
        x = x.contiguous()
        N, CIN, H, Wd = x.shape
        COUT = self.out_channels
        K = self.kernel_size
        P = self.padding
        OP = self.output_padding
        S = self.stride

        OH = (H - 1) * S - 2 * P + K + OP
        OW = (Wd - 1) * S - 2 * P + K + OP

        w = self.conv_transpose.weight.detach().contiguous()
        if self.conv_transpose.bias is not None:
            b = self.conv_transpose.bias.detach().contiguous()
        else:
            b = x.new_zeros(COUT)

        out = torch.empty((N, COUT, OH, OW), dtype=x.dtype, device=x.device)

        BCIN = 8
        grid = (N * OH * OW, COUT)
        _ct_neg_kernel[grid](
            x, w, b, out,
            H, Wd, OH, OW,
            CIN_T=CIN, COUT_T=COUT,
            K_T=K, P_T=P,
            BCIN=BCIN,
        )
        return out
