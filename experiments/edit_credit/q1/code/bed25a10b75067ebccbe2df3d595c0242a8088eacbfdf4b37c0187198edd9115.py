import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_convT_kernel(
    X, Wt, BIAS, OUT,
    S, P, OP,
    CIN, CH, CW, mH, mW, K, KX, KY, KTOT,
    C_OUT,
    IC_PER: tl.constexpr, KTOT_P2: tl.constexpr, C_OUTC: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)

    r = pid_m * C_OUTC + tl.arange(0, C_OUTC)
    oc = r % C_OUT
    yy = r // C_OUT
    xx = pid_b * mW + tl.arange(0, mW)
    rvalid = (yy < mH) & (xx < mW)
    rmask = rvalid & (oc < C_OUT)

    # input gather index per output position (valid where in-bounds, else padded row)
    sx = xx * S - P
    sy = yy * S - P
    ix0 = sx - KX + 1
    iy0 = sy - KY + 1
    ic = tl.arange(0, IC_PER)
    kk = tl.arange(0, KTOT_P2)
    kk_valid = kk < KTOT
    icm = ic < CIN
    # gather index (flattened ic*CIN + ix*CW + iy) for the IC_PER x KTOT_P2 tile
    gidx = (ic[:, None] * CIN + (ix0 + kk[None, :]) * CW + (iy0 + kk[None, :]))
    gvalid = kk_valid[None, :] & icm[:, None] & rvalid[None, :] & (oc < C_OUT)[None, :]
    xb = tl.load(X + pid_b * (CIN * CH * CW) + gidx, mask=gvalid, other=0.0)
    xb = tl.reshape(xb, (IC_PER, KTOT_P2))

    widx = (ic[:, None] * C_OUT + oc[None, :]) * KTOT + kk[None, :]
    wmask = icm[:, None] & (oc < C_OUT)[None, :] & kk_valid[None, :]
    w = tl.load(Wt + widx, mask=wmask, other=0.0)
    w = tl.reshape(w, (IC_PER, C_OUTC, KTOT_P2))
    w = tl.permute(w, (1, 2, 0))  # [C_OUTC, KTOT_P2, IC_PER]

    a = tl.dot(xb, w)  # [C_OUTC, mW]
    b = tl.load(BIAS + oc, mask=(oc < C_OUT), other=0.0)  # [C_OUTC]
    res = -(a + b[:, None])
    tl.store(OUT + pid_b * (C_OUT * mH * mW) + oc[:, None] * (mH * mW) + yy[None, :] * mW + xx[None, :],
             res, mask=rmask)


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
        K = self.kernel_size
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
        C_OUTC = max(1, triton.next_power_of_2(C_OUT))
        IC_PER = max(16, triton.next_power_of_2(CIN))
        KTOT_P2 = max(16, triton.next_power_of_2(KTOT))
        nrow = mH * C_OUT
        grid = (triton.cdiv(nrow, C_OUTC), B)
        _neg_convT_kernel[grid](
            x, Wt, BIAS, out,
            S, P, OP,
            CIN, CH, CW, mH, mW, K, KX, KY, KTOT,
            C_OUT,
            IC_PER=IC_PER, KTOT_P2=KTOT_P2, C_OUTC=C_OUTC,
        )
        return out
