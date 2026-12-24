import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_relu_bias_kernel(
    x_ptr, w_ptr, cbias_ptr, ebias_ptr, out_ptr,
    ID, IH, IW,
    OD, OH, OW,
    SD, SH, SW, PD, PH, PW,
    OC, B,
    NBT, NBOD_TOT,
    KD: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    BLOCK_OC: tl.constexpr, NBOD: tl.constexpr,
):
    pid_ow = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_bt = tl.program_id(2)

    bt_base = pid_bt * NBT
    l = tl.arange(0, NBOD)
    bod = bt_base + l
    bb = bod // OD
    ood = bod % OD

    oc = tl.arange(0, BLOCK_OC)
    oc_mask = oc < OC

    iy0 = pid_oh * SH - PH
    iz0 = pid_ow * SW - PW

    cb_row = tl.load(cbias_ptr + oc, mask=oc_mask, other=0.0)[None, :]
    acc = tl.zeros((NBOD, BLOCK_OC), dtype=tl.float32) + cb_row

    # x index base pieces that do not depend on the D-tap (kd)
    # per-bod: bb*ID*IH*IW ... we build full addr per tap.
    for kh in tl.static_range(KH):
        iy = iy0 + kh
        iy_ok_scalar = (iy >= 0) & (iy < IH)
        iyb = iy  # constant
        for kw in tl.static_range(KW):
            iz = iz0 + kw
            hw_ok = iy_ok_scalar & ((iz >= 0) & (iz < IW))   # program scalar (may be False)
            izc = iz
            # spatial H,W offset common to all bod for this (kh,kw): (iy*IW + iz)
            hw_off = iyb * IW + izc                            # scalar
            for kd in tl.static_range(KD):
                ix = ood * SD - PD + kd                        # [NBOD]
                inx_ok = (ix >= 0) & (ix < ID)                 # [NBOD]
                msk = inx_ok & hw_ok                            # [NBOD]
                xaddr = ((bb * ID + ix) * IH) * IW + hw_off     # [NBOD]
                xv = tl.load(x_ptr + xaddr, mask=msk, other=0.0)  # [NBOD]
                woff = ((oc[None, :] * KD + kd) * KH + kh) * KW + kw
                wv = tl.load(w_ptr + woff, mask=oc_mask[None, :], other=0.0)  # [1,BLOCK_OC]
                acc += xv[:, None] * wv

    eb_row = tl.load(ebias_ptr + oc, mask=oc_mask, other=0.0)[None, :]
    post = tl.maximum(acc, 0.0) + eb_row

    obb = bb[:, None]
    oodc = ood[:, None]
    occ = oc[None, :]
    oaddr = (((obb * OC + occ) * OD + oodc) * OH + pid_oh) * OW + pid_ow
    tl.store(out_ptr + oaddr, post, mask=oc_mask[None, :] & (bod < NBOD_TOT)[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=True)
        self.relu = nn.ReLU()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._out_channels = out_channels
        self._kernel_size = tuple(kernel_size)
        self._stride = tuple(stride)
        self._padding = tuple(padding)

    def forward(self, x):
        B, C, ID, IH, IW = x.shape
        OC = self._out_channels
        KD, KH, KW = self._kernel_size
        SD, SH, SW = self._stride
        PD, PH, PW = self._padding
        OD = (ID + 2 * PD - KD) // SD + 1
        OH = (IH + 2 * PH - KH) // SH + 1
        OW = (IW + 2 * PW - KW) // SW + 1

        x = x.contiguous()
        out = torch.empty((B, OC, OD, OH, OW), device=x.device, dtype=x.dtype)

        NBOD_TOT = B * OD
        NBT = 8
        while (NBOD_TOT % NBT) != 0 or (OW * OH * (NBOD_TOT // NBT)) > 65535:
            NBT += 1
        BLOCK_OC = triton.next_power_of_2(OC)
        grid = (OW, OH, NBOD_TOT // NBT)
        _conv3d_relu_bias_kernel[grid](
            x, self.conv3d.weight, self.conv3d.bias, self.bias, out,
            ID, IH, IW, OD, OH, OW,
            SD, SH, SW, PD, PH, PW,
            OC, B, NBT, NBOD_TOT,
            KD=int(KD), KH=int(KH), KW=int(KW),
            BLOCK_OC=BLOCK_OC, NBOD=NBT,
        )
        return out
