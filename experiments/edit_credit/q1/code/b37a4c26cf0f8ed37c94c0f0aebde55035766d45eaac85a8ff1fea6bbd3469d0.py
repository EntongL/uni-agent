import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_nchw_kernel(
    X, W, Y,
    B, C, D, H, Wd,
    OD, OH, OW,
    KD, KH, KW,
    SD, SH, SW,
    PD, PH, PW,
    DD, DH, DW,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k = tl.arange(0, BLOCK_K)

    # decompose m -> (b, od, oh, ow)
    ow = m % OW
    tmp = m // OW
    oh = tmp % OH
    od = tmp // OH
    b = od // OD

    oc = pid_n

    # input spatial coords (dilated)
    x_id = od * SD - PD
    x_ih = oh * SH - PH
    x_iw = ow * SW - PW

    # weight spatial coords
    w_id = KD - 1 - DD * od
    w_ih = KH - 1 - DH * oh
    w_iw = KW - 1 - DW * ow

    # base offsets
    x_base = ((b * C) * D + x_id) * H * Wd + x_ih * Wd + x_iw
    w_base = ((oc * C) * KD + w_id) * KH * KW + w_ih * KW + w_iw

    x_in = (x_id >= 0) & (x_id < D) & (x_ih >= 0) & (x_ih < H) & (x_iw >= 0) & (x_iw < Wd)
    w_in = (w_id >= 0) & (w_id < KD) & (w_ih >= 0) & (w_ih < KH) & (w_iw >= 0) & (w_iw < KW)

    acc = tl.zeros((BLOCK_M,), dtype=X.dtype.element_ty)

    for ic in range(0, C):
        for id_ in range(0, KD):
            for ih in range(0, KH):
                for iw in range(0, KW):
                    x_off = x_base + ic * D * H * Wd + id_ * H * Wd + ih * Wd + iw
                    w_off = w_base + ic * KD * KH * KW + id_ * KH * KW + ih * KW + iw
                    x = tl.load(X + x_off, mask=x_in, other=0.0)
                    w = tl.load(W + w_off, mask=w_in, other=0.0)
                    acc += x * w

    y_off = ((b * OD + oc) * OD + od) * OH * OW + oh * OW + ow
    y_mask = (m < B * OD * OH * OW) & (oc < OD)
    tl.store(Y + y_off, acc, mask=y_mask)


class ModelNew(nn.Module):
    def __init__(self, conv_params, conv3d_params):
        super().__init__()
        self.conv3d = nn.Conv3d(**conv3d_params)
        self.conv = nn.Conv2d(**conv_params)
        self._w = None
        self._meta = None

    def forward(self, x):
        if self._w is None:
            self._w = self.conv3d.weight.detach().contiguous()
            self._meta = self._conv_meta(x)
        return self._run(x)

    def _conv_meta(self, x):
        B, C, D, H, Wd = x.shape
        w = self.conv3d.weight
        KD, KH, KW = w.shape[2], w.shape[3], w.shape[4]
        SD, SH, SW = self.conv3d.stride
        PD, PH, PW = self.conv3d.padding
        DD, DH, DW = self.conv3d.dilation
        out_od = (D + 2 * PD - DD * (KD - 1) - 1) // SD + 1
        out_oh = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        out_ow = (Wd + 2 * PW - DW * (KW - 1) - 1) // SW + 1
        return (B, C, D, H, Wd, out_od, out_oh, out_ow, KD, KH, KW,
                SD, SH, SW, PD, PH, PW, DD, DH, DW)

    def _run(self, x):
        (B, C, D, H, Wd, out_od, out_oh, out_ow, KD, KH, KW,
         SD, SH, SW, PD, PH, PW, DD, DH, DW) = self._meta
        w = self._w
        out = torch.empty((B, C, out_od, out_oh, out_ow), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_K = 16
        grid = (triton.cdiv(B * out_od * out_oh * out_ow, BLOCK_M), C)
        _conv3d_nchw_kernel[grid](
            x, w, out,
            B, C, D, H, Wd,
            out_od, out_oh, out_ow,
            KD, KH, KW,
            SD, SH, SW,
            PD, PH, PW,
            DD, DH, DW,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out
