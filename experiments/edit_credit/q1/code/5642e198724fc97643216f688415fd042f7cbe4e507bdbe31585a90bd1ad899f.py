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
    BCO: tl.constexpr,
):
    pid_oh = tl.program_id(0)
    pid_ow = tl.program_id(1)
    pid_cb = tl.program_id(2)

    b_lo = pid_cb * BCO

    b = b_lo + tl.arange(0, BCO)
    cin = tl.arange(0, CIN_T)

    WK2 = K_T * K_T
    WK = K_T

    # big 64-bit spatial bases
    HWd_i64 = (H.to(tl.int64) * Wd)
    OHOW_i64 = (OH.to(tl.int64) * OW)

    acc = tl.zeros((BCO, COUT_T), dtype=X.dtype.element_ty)

    for kh in tl.static_range(K_T):
        for kw in tl.static_range(K_T):
            in_h = pid_oh - (kh - P_T)
            in_w = pid_ow - (kw - P_T)
            vin = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < Wd)

            # X[b, cin, in_h, in_w] -> (BCO, CIN_T)
            xb = (b[:, None] * CIN_T + cin[None, :]).to(tl.int64) * HWd_i64 \
                + in_h * Wd + in_w
            xg = tl.load(X + xb)
            xg = tl.where(vin, xg, 0.0)

            # W[co, cin, kh, kw] -> (COUT_T, CIN_T)
            widx = (tl.arange(0, COUT_T)[:, None] * (CIN_T * WK2)) \
                + (cin[None, :] * WK2) + (kh * WK + kw)
            wg = tl.load(W + widx)
            wg = tl.where(vin, wg, 0.0)

            acc += tl.sum(xg[:, None, :] * wg[None, :, :], axis=2)  # (BCO, COUT_T)

    bias = tl.load(B + tl.arange(0, COUT_T))
    acc = -(acc + bias[None, :])

    # OUT[b, co, oh, ow]
    obase = (b[:, None] * COUT_T + tl.arange(0, COUT_T)[None, :]).to(tl.int64) * OHOW_i64
    optr = OUT + obase + pid_oh * OW + pid_ow
    tl.store(optr, acc)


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

        BCO = 4
        CB = N // BCO
        grid = (OH, OW, CB)
        _ct_neg_kernel[grid](
            x, w, b, out,
            H, Wd, OH, OW,
            CIN_T=CIN, COUT_T=COUT,
            K_T=K, P_T=P,
            BCO=BCO,
        )
        return out
