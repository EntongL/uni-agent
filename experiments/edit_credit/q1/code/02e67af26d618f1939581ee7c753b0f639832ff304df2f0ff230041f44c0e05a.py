import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_convT_kernel(
    X, Wt, BIAS, OUT,
    S, P, OP,
    CIN, KX, KY, KTOT,
    CH, CW, mH, mW, C_OUT,
    CIN_P2: tl.constexpr, KTOT_P2: tl.constexpr, C_OUT_P2: tl.constexpr,
    COUTP: tl.constexpr, MHP: tl.constexpr, MWP: tl.constexpr,
):
    pid_row = tl.program_id(0)
    yy = pid_row % MHP
    bb = pid_row // MHP

    ic = tl.arange(0, CIN_P2)
    kk = tl.arange(0, KTOT_P2)
    oc = tl.arange(0, C_OUT_P2)
    xx = tl.arange(0, MWP)

    icm = ic < CIN
    kk_valid = kk < KTOT
    oc_valid = oc < C_OUT
    xx_valid = xx < MWP

    sx = xx * S - P
    sy = yy * S - P
    ix0 = sx - KX + 1
    iy0 = sy - KY + 1
    ixk = ix0 + kk
    iyk = iy0 + kk
    inb = (ixk >= 0) & (ixk < CW) & (iyk >= 0) & (iyk < CH)
    xb_mask = icm[:, None] & kk_valid[None, :] & xx_valid[None, :] & inb[None, :]
    flat_in = bb * (CIN * CH * CW) + ic[:, None] * (CH * CW) + iyk[None, :] * CW + ixk[None, :]
    xb = tl.load(X + flat_in, mask=xb_mask, other=0.0)

    widx = (ic[:, None, None] * C_OUT + oc[None, :, None]) * KTOT + kk[None, None, :]
    w_mask = icm[:, None, None] & oc_valid[None, :, None] & kk_valid[None, None, :]
    w = tl.load(Wt + widx, mask=w_mask, other=0.0)
    w = tl.reshape(w, (CIN_P2, C_OUT_P2 * KTOT_P2))
    w = tl.permute(w, (1, 0))
    a = tl.dot(xb, w)  # [MWP, C_OUT_P2*KTOT_P2]
    a = tl.reshape(a, (MWP, C_OUT_P2, KTOT_P2))
    s = tl.sum(a, 2)  # [MWP, C_OUT_P2]

    b = tl.load(BIAS + oc, mask=oc_valid, other=0.0)  # [C_OUT_P2]
    res = -(s + b[None, :])
    out_mask = xx_valid[:, None] & oc_valid[None, :]
    out_idx = bb * (C_OUT * mH * mW) + oc[None, :] * (mH * mW) + yy * mW + xx[:, None]
    tl.store(OUT + out_idx, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.use_bias = bias
        self.conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
            output_padding=output_padding, bias=bias,
        )

    def forward(self, x):
        x = x.contiguous()
        B, CIN, CH, CW = x.shape
        C_OUT = self.out_channels
        S = self.stride
        P = self.padding
        OP = self.output_padding
        weight = self.conv.weight
        kH = weight.shape[2]
        kW = weight.shape[3]
        KX, KY = kW, kH
        KTOT = KX * KY
        mH = S * (CH - 1) + kH - 2 * P + OP + 1
        mW = S * (CW - 1) + kW - 2 * P + OP + 1
        dev = x.device
        Wt = weight.permute(1, 0, 2, 3).contiguous()  # [ic, oc, kH, kW]
        BIAS = self.conv.bias if self.use_bias else Wt

        out = torch.empty((B, C_OUT, mH, mW), device=dev, dtype=x.dtype)
        CIN_P2 = max(16, triton.next_power_of_2(CIN))
        KTOT_P2 = max(16, triton.next_power_of_2(KTOT))
        C_OUT_P2 = max(16, triton.next_power_of_2(C_OUT))
        MHP = mH
        MWP = triton.next_power_of_2(mW)
        grid = (B * MHP, 1)
        _neg_convT_kernel[grid](
            x, Wt, BIAS, out,
            S, P, OP,
            CIN, KX, KY, KTOT,
            CH, CW, mH, mW, C_OUT,
            CIN_P2=CIN_P2, KTOT_P2=KTOT_P2, C_OUT_P2=C_OUT_P2,
            COUTP=C_OUT, MHP=MHP, MWP=MWP,
        )
        return out
