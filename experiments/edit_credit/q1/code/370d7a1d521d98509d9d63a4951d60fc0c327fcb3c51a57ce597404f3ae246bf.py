import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_convT_kernel(
    X, Wt, BIAS, OUT,
    S, P, OP,
    CIN, COUT, CH, CW, mH, mW, KX, KY, KTOT,
    CIN_P2: tl.constexpr, KTOT_P2: tl.constexpr, COUT_P2: tl.constexpr,
    COUTP: tl.constexpr, MHP: tl.constexpr, MWP: tl.constexpr,
):
    pid_row = tl.program_id(0)
    yy = pid_row % MHP
    bb = pid_row // MHP

    ic = tl.arange(0, CIN_P2)
    kk = tl.arange(0, KTOT_P2)
    oc = tl.arange(0, COUT_P2)
    xx = tl.arange(0, MWP)

    icm = ic < CIN
    kkm = kk < KTOT
    ocm = oc < COUT
    xxm = xx < MWP

    sx = xx * S - P
    sy = yy * S - P
    ix0 = sx - KX + 1
    iy0 = sy - KY + 1
    ixk = ix0 + kk
    iyk = iy0 + kk
    inb = (ixk >= 0) & (ixk < CW) & (iyk >= 0) & (iyk < CH)
    xb_mask = icm[:, None] & kkm[None, :] & xxm[None, :] & inb[None, :]
    flat_in = bb * (CIN * CH * CW) + ic[:, None] * (CH * CW) + iyk[None, :] * CW + ixk[None, :]
    xb = tl.load(X + flat_in, mask=xb_mask, other=0.0)  # [CIN_P2, MWP]

    # weight block: oc[kk] * CIN_P2 + ic  -> [COUT_P2, KTOT_P2, CIN_P2]
    wb = tl.zeros((COUT_P2, KTOT_P2, CIN_P2), dtype=X.dtype.element_ty)
    for kk_i in tl.range(0, KTOT_P2):
        kkv = kk_i
        widx = (oc[:, None] * KTOT + kkv) * CIN + ic[None, :]
        wv = tl.load(Wt + widx, mask=ocm[:, None] & (kkv < KTOT) & icm[None, :], other=0.0)  # [COUT_P2, CIN_P2]
        wb = wb + wv[:, None, :] * (kk == kkv)[None, :, None]

    # permute -> [COUT_P2, CIN_P2, KTOT_P2]; transpose M2 [CIN_P2, KTOT_P2]
    M1 = tl.permute(wb, (1, 2, 0))  # [CIN_P2, KTOT_P2, COUT_P2]
    M2 = tl.permute(M1, (0, 2, 1))  # [CIN_P2, KTOT_P2, COUT_P2]
    a = tl.dot(xb, M2)  # [CIN_P2, COUT_P2]
    s = tl.sum(a, 0)  # [COUT_P2]

    bv = tl.load(BIAS + oc, mask=ocm, other=0.0)  # [COUT_P2]
    res = -(s + bv)  # [COUT_P2]
    out_idx = bb * (COUT * mH * mW) + oc * (mH * mW) + yy * mW + xx
    tl.store(OUT + out_idx, res[:, None], mask=ocm[:, None] & xxm[None, :])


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
        COUT = self.out_channels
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
        Wt = weight.permute(1, 0, 2, 3).contiguous()  # [oc, ic, kH, kW]
        BIAS = self.conv.bias if self.use_bias else Wt

        out = torch.empty((B, COUT, mH, mW), device=dev, dtype=x.dtype)
        CIN_P2 = max(16, triton.next_power_of_2(CIN))
        KTOT_P2 = max(16, triton.next_power_of_2(KTOT))
        COUT_P2 = max(16, triton.next_power_of_2(COUT))
        MHP = mH
        MWP = triton.next_power_of_2(mW)
        grid = (B * MHP, 1)
        _neg_convT_kernel[grid](
            x, Wt, BIAS, out,
            S, P, OP,
            CIN, COUT, CH, CW, mH, mW, KX, KY, KTOT,
            CIN_P2=CIN_P2, KTOT_P2=KTOT_P2, COUT_P2=COUT_P2,
            COUTP=COUT, MHP=MHP, MWP=MWP,
        )
        return out
