import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(
    X, W, OUT,
    C_IN, C_OUT, K, S, P, OP,
    C_H, C_W, Wdim, mH, mW,
    IC_PERC: tl.constexpr, KX_PERC: tl.constexpr, KY_PERC: tl.constexpr,
):
    pid_hw = tl.program_id(0)
    pid_ic = tl.program_id(1)
    pid_b = tl.program_id(2)

    Wloc = Wdim
    y = pid_hw // Wloc
    x = pid_hw % Wloc
    ic0 = pid_ic * IC_PERC
    ic_idx = ic0 + tl.arange(0, IC_PERC)
    ic_mask = ic_idx < C_IN

    hx = (y - P) // S
    wx = (x - P) // S
    inr_y = (y - P) % S
    inr_x = (x - P) % S
    pv = (inr_y == 0) & (inr_x == 0) & (hx >= 0) & (hx < C_H) & (wx >= 0) & (wx < C_W)

    ky_i = hx - P + tl.arange(0, KY_PERC)
    kx_i = wx - P + tl.arange(0, KX_PERC)
    kx_m = (kx_i >= 0) & (kx_i < K)
    ky_m = (ky_i >= 0) & (ky_i < K)
    kmask = ky_m[:, None] & kx_m[None, :]
    kyc = tl.maximum(tl.minimum(ky_i, C_H - 1), 0)
    kxc = tl.maximum(tl.minimum(kx_i, C_W - 1), 0)
    xptr = X + pid_b * C_IN * C_H * C_W \
        + ic_idx[:, None, None] * (C_H * C_W) \
        + kyc[None, :, None] * C_W \
        + kxc[None, None, :]
    xv = tl.load(xptr, mask=ic_mask[:, None, None] & kmask[None, :, :] & pv, other=0.0)

    ky_k = P - tl.arange(0, KY_PERC)
    kx_k = P - tl.arange(0, KX_PERC)
    kym = (ky_k >= 0) & (ky_k < K)
    kxm = (kx_k >= 0) & (kx_k < K)
    km2 = kym[:, None] & kxm[None, :]
    kyc2 = tl.maximum(tl.minimum(ky_k, K - 1), 0)
    kxc2 = tl.maximum(tl.minimum(kx_k, K - 1), 0)
    oc_idx = tl.arange(0, C_OUT)
    wptr = W + ic_idx[None, :, None, None] * (C_OUT * K * K) \
        + oc_idx[:, None, None, None] * (K * K) \
        + kyc2[None, None, :, None] * K \
        + kxc2[None, None, None, :]
    wtile = tl.load(wptr, mask=km2[None, None, :, :], other=0.0)

    prod = xv[None, :, :, :] * wtile  # [OC, IC, KY, KX]
    out_c = tl.sum(tl.sum(tl.sum(prod, 3), 2), 1)  # [OC]
    tl.store(OUT + pid_b * C_OUT * mH * mW + oc_idx * (mH * mW) + y * mW + x, out_c)


@triton.jit
def _finalize_kernel(ACC, BIAS, OUT, mH, mW, C_OUT, HAS_BIAS: tl.constexpr, BLK: tl.constexpr):
    pid = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs = pid * BLK + tl.arange(0, BLK)
    total = mH * mW * C_OUT
    m = offs < total
    base = ACC + pid_b * total
    v = tl.load(base + offs, mask=m, other=0.0)
    if HAS_BIAS:
        oc = offs % C_OUT
        bv = tl.load(BIAS + oc, mask=m, other=0.0)
        v = v + bv
    tl.store(OUT + pid_b * total + offs, -v, mask=m)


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
        B, C_IN, H, W = x.shape
        C_OUT = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        mH = S * (H - 1) + K - 2 * P + OP + 1
        mW = S * (W - 1) + K - 2 * P + OP + 1
        dev = x.device

        weight = self.conv.weight
        kH = weight.shape[2]
        kW = weight.shape[3]
        Wt = weight.permute(1, 0, 2, 3).contiguous()  # [ic, oc, kH, kW]
        BIAS = self.conv.bias if self.use_bias else None

        acc = torch.empty((B, C_OUT, mH, mW), device=dev, dtype=x.dtype)
        out = torch.empty((B, C_OUT, mH, mW), device=dev, dtype=x.dtype)

        IC_PER = 16
        IC_PERC = max(IC_PER, triton.next_power_of_2(C_IN))
        KY_PERC = triton.next_power_of_2(kH)
        KX_PERC = triton.next_power_of_2(kW)

        n_ic = (C_IN + IC_PER - 1) // IC_PER
        HW = mH * mW
        grid = (HW, n_ic, B)
        _convT_kernel[grid](
            x, Wt, acc,
            C_IN, C_OUT, K, S, P, OP,
            H, W, W, mH, mW,
            IC_PERC=IC_PERC, KX_PERC=KX_PERC, KY_PERC=KY_PERC,
        )

        BLK = 256
        total = mH * mW * C_OUT
        fin_grid = ((total + BLK - 1) // BLK, B)
        _finalize_kernel[fin_grid](
            acc, BIAS if BIAS is not None else Wt, out,
            mH, mW, C_OUT, HAS_BIAS=self.use_bias, BLK=BLK,
        )
        return out
