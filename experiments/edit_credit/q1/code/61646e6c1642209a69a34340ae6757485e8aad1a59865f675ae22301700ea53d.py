import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(
    X, W, OUT,
    C_IN, C_OUT, K, S, P, OP,
    C_H, C_W, mH, mW, KX_PER, KY_PER,
    HAS_BIAS: tl.constexpr,
    IC_PERC: tl.constexpr, KX_PERC: tl.constexpr, KY_PERC: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_ic = tl.program_id(2)
    pid_b = tl.program_id(3)

    h = pid_h
    w = pid_w
    ic0 = pid_ic * IC_PERC
    ic_idx = ic0 + tl.arange(0, IC_PERC)
    ic_mask = ic_idx < C_IN

    h_valid = (h >= 0) & (h < C_H)
    w_valid = (w >= 0) & (w < C_W)
    pv = h_valid & w_valid

    xoff = ((ic_idx * C_H + h) * C_W + w)
    xv = tl.load(X + pid_b * C_IN * C_H * C_W + xoff, mask=ic_mask & pv, other=0.0)

    kx0 = w - KX_PER
    ky0 = h - KY_PER
    ky_i = ky0 + tl.arange(0, KY_PERC)
    kx_i = kx0 + tl.arange(0, KX_PERC)
    w_mask = (ic_mask[:, None, None]
              & (ky_i[None, :, None] >= 0) & (ky_i[None, :, None] < K)
              & (kx_i[None, None, :] >= 0) & (kx_i[None, None, :] < K))
    wtile = tl.load(W + ic_idx[:, None, None] * C_OUT * K * K
                    + ky_i[None, :, None] * K + kx_i[None, None, :],
                    mask=w_mask, other=0.0)
    wtile = tl.trans(tl.trans(wtile, (1, 0, 2, 3)), (0, 1, 3, 2))

    prod = xv[:, None, None] * wtile
    contrib = tl.sum(tl.sum(tl.sum(prod, 3), 2), 1)

    oH = h * S - P
    oW = w * S - P
    oc_idx = tl.arange(0, C_OUT)
    for kx in tl.static_range(KX_PERC):
        x2 = oW + kx
        for ky in tl.static_range(KY_PERC):
            y2 = oH + ky
            if (x2 >= 0) and (x2 < mW) and (y2 >= 0) and (y2 < mH):
                optr = OUT + pid_b * C_OUT * mH * mW + oc_idx * (mH * mW) + y2 * mW + x2
                tl.atomic_add(optr, contrib, mask=pv)


@triton.jit
def _negb_kernel(ACC, BIAS, OUT, mH, mW, C_OUT, HAS_BIAS: tl.constexpr, BLK: tl.constexpr):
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
        in_c = weight.shape[1]
        kH = weight.shape[2]
        kW = weight.shape[3]
        Wt = weight.permute(1, 0, 2, 3).contiguous()
        BIAS = self.conv.bias if self.use_bias else None

        acc = torch.zeros((B, C_OUT, mH, mW), device=dev, dtype=x.dtype)
        out = torch.empty((B, C_OUT, mH, mW), device=dev, dtype=x.dtype)

        IC_PER = 32
        IC_PERC = max(IC_PER, triton.next_power_of_2(C_IN))
        KY_PERC = triton.next_power_of_2(kH)
        KX_PERC = triton.next_power_of_2(kW)

        grid = (H, W, (C_IN + IC_PER - 1) // IC_PER, B)
        _convT_kernel[grid](
            x, Wt, acc,
            C_IN, C_OUT, K, S, P, OP,
            H, W, mH, mW, kW, kH,
            HAS_BIAS=self.use_bias,
            IC_PERC=IC_PERC, KX_PERC=KX_PERC, KY_PERC=KY_PERC,
        )

        BLK = 256
        total = mH * mW * C_OUT
        negb_grid = ((total + BLK - 1) // BLK, B)
        _negb_kernel[negb_grid](
            acc, BIAS if BIAS is not None else Wt, out,
            mH, mW, C_OUT, HAS_BIAS=self.use_bias, BLK=BLK,
        )
        return out
