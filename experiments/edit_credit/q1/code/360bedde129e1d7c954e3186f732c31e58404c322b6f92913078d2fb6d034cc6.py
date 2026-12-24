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
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    # spatial / channel tile this program owns
    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    k0 = pid_k * BLOCK_K

    # decode m -> (b, od, oh, ow)
    ow = m0 + tl.arange(0, BLOCK_M)
    tmp = ow // OW
    oh = tmp // OH
    b_od = tmp // (OH * OW)
    od = b_od % OD
    b = b_od // OD

    # decode n -> (oc, ic)
    ic = n0 + tl.arange(0, BLOCK_N)
    oc = ic // C
    ic = ic % C

    # decode k -> (kd, kh, kw)
    kw = k0 + tl.arange(0, BLOCK_K)
    tmpk = kw // KW
    kh = tmpk // KH
    kd = tmpk // (KH * KW)

    # input spatial coords (broadcast over the M tile)
    id_ = od * SD - PD + kd * DD
    ih = oh[:, None] * SH - PH + kh[None, :] * DH
    iw = ow[:, None] * SW - PW + kw[None, :] * DW

    # input pointer: x[b, ic, id, ih, iw]
    # strides: b: C*D*H*W, ic: D*H*W, id: H*W, ih: W, iw: 1
    x_base = x_ptr + b[None, :, None, None] * (C * D * H * W) \
        + ic[:, None, None, None] * (D * H * W) \
        + id_[None, None, :, None] * (H * W) \
        + ih[None, None, None, :] * W \
        + iw[None, None, None, :]

    valid = (id_[None, None, :, None] >= 0) & (id_[None, None, :, None] < D) \
        & (ih[None, None, None, :] >= 0) & (ih[None, None, None, :] < H) \
        & (iw[None, None, None, :] >= 0) & (iw[None, None, None, :] < W)

    x = tl.load(x_base, mask=valid, other=0.0)

    # weight: w[oc, ic, kd, kh, kw]
    # strides: oc: C*KD*KH*KW, ic: KD*KH*KW, kd: KH*KW, kh: KW, kw: 1
    w_base = w_ptr + oc[:, None, None, None] * (C * KD * KH * KW) \
        + ic[:, None, None, None] * (KD * KH * KW) \
        + kd[None, None, :, None] * (KH * KW) \
        + kh[None, None, None, :] * KW \
        + kw[None, None, None, :]

    w = tl.load(w_base)

    # reduce over ic (N) and (kd,kh,kw) (K)
    prod = tl.sum(x * w, axis=1)
    prod = tl.sum(prod, axis=1)
    prod = tl.reshape(prod, (BLOCK_M, BLOCK_N))

    # out[b, oc, od, oh, ow]
    out_base = out_ptr + b[:, None] * (OC * D * H * W) \
        + oc[None, :] * (D * H * W) \
        + od[:, None] * (H * W) \
        + oh[:, None] * W \
        + ow[:, None]

    tl.store(out_base, prod, mask=(ow[:, None] < OW))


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
        BLOCK_N = 32
        BLOCK_K = 32

        grid = (triton.cdiv(OD * OH * OW, BLOCK_M),
                triton.cdiv(OC * C, BLOCK_N),
                triton.cdiv(KD * KH * KW, BLOCK_K))

        _conv3d_kernel[grid](
            x, w, out,
            B, C, D, H, W,
            OD, OH, OW,
            KD, KH, KW,
            SD, SH, SW,
            PD, PH, PW,
            DD, DH, DW,
            OC,
            BLOCK_M, BLOCK_N, BLOCK_K,
        )
        return out
