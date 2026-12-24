import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_kernel(
    x_ptr, w_ptr, out_ptr,
    B, C, D, H, W,
    OD, OH, OW,
    KD, KH, KW,
    SD, SH, SW,
    PD, PH, PW,
    DD, DH, DW,
    OC,
    NUM_M,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(1)
    oc = pid_n

    for m0 in tl.range(0, NUM_M, BLOCK_M * tl.num_programs(0)):
        # decode flat spatial index m -> (b, od, oh, ow)
        m = m0 + tl.arange(0, BLOCK_M)
        ow = m % OW
        tmp = m // OW
        oh = tmp % OH
        b_od = tmp // OH
        od = b_od % OD
        b = b_od // OD

        acc = tl.zeros((BLOCK_M,), dtype=x_ptr.dtype.element_ty)

        # K = (ic, kd, kh, kw); loop over K in 1D tiles
        for k0 in range(0, C * KD * KH * KW, BLOCK_K):
            kk = k0 + tl.arange(0, BLOCK_K)
            kw = kk % KW
            kh = (kk // KW) % KH
            kd = (kk // (KW * KH)) % KD
            ic = kk // (KW * KH * KD)

            # input spatial coords (1D: M)
            id_ = od * SD - PD + kd * DD
            ih = oh * SH - PH + kh * DH
            iw = ow * SW - PW + kw * DW

            # x[b, ic, id, ih, iw]
            x_base = x_ptr + b * (C * D * H * W) \
                + ic * (D * H * W) \
                + id_ * (H * W) \
                + ih * W \
                + iw

            valid = (id_ >= 0) & (id_ < D) \
                & (ih >= 0) & (ih < H) \
                & (iw >= 0) & (iw < W)

            x = tl.load(x_base, mask=valid, other=0.0)

            # w[oc, ic, kd, kh, kw]
            w_base = w_ptr + oc * (C * KD * KH * KW) \
                + ic * (KD * KH * KW) \
                + kd * (KH * KW) \
                + kh * KW \
                + kw

            w = tl.load(w_base)

            acc += x * w

        # out[b, oc, od, oh, ow]
        out_base = out_ptr + b * (OC * OD * OH * OW) \
            + oc * (OD * OH * OW) \
            + od * (OH * OW) \
            + oh * OW \
            + ow

        tl.store(out_base, acc, mask=(m < OD * OH * OW))


class ModelNew(nn.Module):
    def __init__(self, conv_params, conv3d_params):
        super().__init__()
        self.conv = nn.Conv2d(**conv_params)
        self.conv3d = nn.Conv3d(**conv3d_params)

    def forward(self, x):
        w = self.conv3d.weight
        B, C, D, H, W = x.shape
        KD, KH, KW = self.conv3d.kernel_size
        SD, SH, SW = self.conv3d.stride
        PD, PH, PW = self.conv3d.padding
        DD, DH, DW = self.conv3d.dilation
        OC = self.conv3d.out_channels

        OD = (D + 2 * PD - DD * (KD - 1) - 1) // SD + 1
        OH = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        OW = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1

        out = torch.empty((B, OC, OD, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_K = 32

        NUM_M = OD * OH * OW
        grid = (256, OC)

        _conv3d_kernel[grid](
            x, w, out,
            B, C, D, H, W,
            OD, OH, OW,
            KD, KH, KW,
            SD, SH, SW,
            PD, PH, PW,
            DD, DH, DW,
            OC,
            NUM_M,
            BLOCK_M, BLOCK_K,
        )
        return out
