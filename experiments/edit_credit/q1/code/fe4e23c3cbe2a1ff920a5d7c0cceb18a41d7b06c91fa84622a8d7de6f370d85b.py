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
    NBT,                      # number of (b,od) units handled per program (B*OD divisible)
    NBOD_TOT,                 # = B*OD
    KD: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    BLOCK_OC: tl.constexpr, NBOD: tl.constexpr,
):
    pid_ow = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_bt = tl.program_id(2)          # in [0, NBOD_TOT // NBT)

    # this program's (b,od) tile: consecutive global bod indices
    bt_base = pid_bt * NBT            # global (b*OD + od) start, multiple of NBT
    l = tl.arange(0, NBOD)            # local index within tile
    bod = bt_base + l                 # [NBOD] global bod = b*OD + od
    bb = bod // OD                    # [NBOD] batch
    ood = bod % OD                    # [NBOD] out-depth

    oc = tl.arange(0, BLOCK_OC)       # [BLOCK_OC]
    oc_mask = oc < OC                 # [BLOCK_OC]

    # program-constant spatial base for H,W taps (ow,oh fixed here)
    iy0 = pid_oh * SH - PH
    iz0 = pid_ow * SW - PW

    # accumulators [NBOD, BLOCK_OC], init to conv bias (pre-ReLU)
    cb_row = tl.load(cbias_ptr + oc, mask=oc_mask, other=0.0)[None, :]  # [1, BLOCK_OC]
    acc = tl.zeros((NBOD, BLOCK_OC), dtype=tl.float32) + cb_row         # [NBOD, BLOCK_OC]

    for kd in tl.static_range(KD):
        for kh in tl.static_range(KH):
            iy = iy0 + kh
            iny_ok = (iy >= 0) & (iy < IH)          # program scalar
            for kw in tl.static_range(KW):
                iz = iz0 + kw
                tap_hw_ok = iny_ok & ((iz >= 0) & (iz < IW))   # program scalar
                if tap_hw_ok:
                    # per-bod D coordinate and bound
                    ix = ood * SD - PD + kd          # [NBOD]
                    inx_ok = (ix >= 0) & (ix < ID)   # [NBOD]
                    # x[b,0,ix,iy,iz]  (IC==1) ; addr [NBOD]
                    xaddr = ((bb * ID + ix) * IH + iy) * IW + iz
                    xv = tl.load(x_ptr + xaddr, mask=inx_ok, other=0.0)  # [NBOD]
                    # w[oc,0,kd,kh,kw] -> [BLOCK_OC]
                    woff = ((oc[None, :] * KD + kd) * KH + kh) * KW + kw
                    wv = tl.load(w_ptr + woff, mask=oc_mask[None, :], other=0.0)  # [1,BLOCK_OC]
                    acc += xv[:, None] * wv          # [NBOD, BLOCK_OC]

    eb_row = tl.load(ebias_ptr + oc, mask=oc_mask, other=0.0)[None, :]  # [1,BLOCK_OC]
    post = tl.maximum(acc, 0.0) + eb_row             # ReLU then add self.bias

    # out[b, oc, od, oh, ow]; addr [NBOD, BLOCK_OC]
    obb = bb[:, None]                 # [NBOD,1]
    oodc = ood[:, None]               # [NBOD,1]
    occ = oc[None, :]                 # [1,BLOCK_OC]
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

        NBOD_TOT = B * OD                      # 64*16 = 1024
        # choose NBT so total programs = OW*OH*(NBOD_TOT//NBT) <= 65535 and NBOD_TOT%NBT==0
        # OW*OH*NBOD_TOT = 262144 ; need NBT >= 262144/65535 ~ 4 -> use 8 (divides 1024)
        NBT = 8
        while (NBOD_TOT % NBT) != 0 or (OW * OH * (NBOD_TOT // NBT)) > 65535:
            NBT += 1
        NBOD = NBT
        BLOCK_OC = triton.next_power_of_2(OC)
        grid = (OW, OH, NBOD_TOT // NBT)
        _conv3d_relu_bias_kernel[grid](
            x, self.conv3d.weight, self.conv3d.bias, self.bias, out,
            ID, IH, IW, OD, OH, OW,
            SD, SH, SW, PD, PH, PW,
            OC, B, NBT, NBOD_TOT,
            KD=int(KD), KH=int(KH), KW=int(KW),
            BLOCK_OC=BLOCK_OC, NBOD=NBOD,
        )
        return out
