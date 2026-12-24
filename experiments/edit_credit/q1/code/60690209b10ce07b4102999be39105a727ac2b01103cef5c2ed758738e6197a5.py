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

    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N

    # decode m -> (b, od, oh, ow)
    ow = m0 + tl.arange(0, BLOCK_M)
    tmp = ow // OW
    oh = tmp // OH
    b_od = tmp // (OH * OW)
    od = b_od % OD
    b = b_od // OD

    # decode n -> oc
    oc = n0 + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)

    # K = (ic, kd, kh, kw); loop over K in 2D tiles
    for k0 in range(0, C * KD * KH * KW, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        kw = kk % KW
        kh = (kk // KW) % KH
        kd = (kk // (KW * KH)) % KD
        ic = kk // (KW * KH * KD)

        # input spatial coords (2D: M x K)
        id_ = od[:, None] * SD - PD + kd[None, :] * DD
        ih = oh[:, None] * SH - PH + kh[None, :] * DH
        iw = ow[:, None] * SW - PW + kw[None, :] * DW

        # x[b, ic, id, ih, iw]
        x_base = x_ptr + b[:, None] * (C * D * H * W) \
            + ic[None, :] * (D * H * W) \
            + id_ * (H * W) \
            + ih * W \
            + iw

        valid = (id_ >= 0) & (id_ < D) \
            & (ih >= 0) & (ih < H) \
            & (iw >= 0) & (iw < W)

        x = tl.load(x_base, mask=valid, other=0.0)

        # w[oc, ic, kd, kh, kw]
        w_base = w_ptr + oc[:, None] * (C * KD * KH * KW) \
            + ic[None, :] * (KD * KH * KW) \
            + kd[None, :] * (KH * KW) \
            + kh[None, :] * KW \
            + kw[None, :]

        w = tl.load(w_base)

        acc += tl.dot(x, tl.trans(w))

    # out[b, oc, od, oh, ow]
    out_base = out_ptr + b[:, None] * (OC * D * H * W) \
        + oc[None, :] * (D * H * W) \
        + od[:, None] * (H * W) \
        + oh[:, None] * W \
        + ow[:, None]

    tl.store(out_base, acc, mask=(ow[:, None] < OW))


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

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32

        grid = (triton.cdiv(OD * OH * OW, BLOCK_M),
                triton.cdiv(OC, BLOCK_N))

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
