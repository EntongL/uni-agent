import math

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_triu_deg2rad_conv_bias_kernel(
    Xp,            # (B, IC, H, W) input activations (before triu/deg2rad)
    Wp,            # (OC, IC, KH, KW) conv weight
    CBp,           # (OC,) conv internal bias
    BP,            # (OC, 1, 1) extra bias
    Op,            # (B, OC, OH, OW) output
    B, IC, OC,
    H, W, OH, OW,
    KH: tl.constexpr, KW: tl.constexpr,
    offset,
    DEGRAD: tl.constexpr,
    BOH: tl.constexpr, BOW: tl.constexpr,
):
    pid_m = tl.program_id(0)   # over OH tiles
    pid_n = tl.program_id(1)   # over OW tiles
    pid_bn = tl.program_id(2)  # over (B * OC) combined

    pid_b = pid_bn // OC
    pid_oc = pid_bn % OC

    oh_base = pid_m * BOH
    ow_base = pid_n * BOW

    oh_idx = oh_base + tl.arange(0, BOH)
    ow_idx = ow_base + tl.arange(0, BOW)

    # output spatial bounds (defensive; valid conv keeps in-bounds already)
    oh_valid = (oh_idx < OH)[:, None]
    ow_valid = (ow_idx < OW)[None, :]
    out_valid = oh_valid & ow_valid

    acc = tl.zeros((BOH, BOW), dtype=Xp.dtype.element_ty)

    x_base = Xp + pid_b * IC * H * W
    # weight row base for this oc: Wp[oc, ic, kh, kw] laid out (OC,IC,KH,KW)
    w_base = Wp + pid_oc * (IC * KH * KW)

    for ic in tl.range(0, IC):
        x_ic = x_base + ic * H * W
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                # input coords for this tap
                ih = oh_idx + kh          # (BOH,)
                iw = ow_idx + kw          # (BOW,)
                # load tile (BOH, BOW): x[b, ic, ih_i, iw_j]
                ptrs = x_ic + (ih[:, None]) * W + (iw[None, :])
                xv = tl.load(ptrs)
                # triu mask on (H,W): keep column(iw) >= row(ih) + offset
                triu_mask = (iw[None, :] >= (ih[:, None] + offset))
                xv = tl.where(triu_mask, xv, 0.0)
                # deg2rad
                xv = xv * DEGRAD
                wval = tl.load(w_base + ic * (KH * KW) + kh * KW + kw)
                acc += wval * xv

    # biases: conv internal bias[oc] + extra bias[oc,0,0]
    cb = tl.load(CBp + pid_oc)
    eb = tl.load(BP + pid_oc)
    acc += (cb + eb)

    # store
    optr = Op + ((pid_b * OC + pid_oc) * OH) * OW
    optr = optr + oh_idx[:, None] * OW + ow_idx[None, :]
    tl.store(optr, acc, mask=out_valid)


def _pow2_floor(v: int) -> int:
    v = max(1, int(v))
    return 1 << (v.bit_length() - 1)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, bias_shape: tuple, offset: int = 0):
        super().__init__()
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kh = int(kernel_size[0])
        self._kw = int(kernel_size[1])
        self._offset = int(offset)
        # Mirror reference parameter structure so state_dict transfers by name.
        self.conv2d = torch.nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def _pick_tiles(self, B: int, OC: int, OH: int, OW: int):
        # Ascend coreDim: total launched programs must be <= 65535.
        # Start generous, shrink pow2 tiles deterministically until within budget.
        bn_axis = B * OC
        BOH = 32
        BOW = 64
        for _ in range(12):
            gm = triton.cdiv(OH, BOH)
            gn = triton.cdiv(OW, BOW)
            if gm * gn * bn_axis <= 65535:
                return BOH, BOW
            # shrink the larger pow2 spatial tile by one level
            if BOW >= BOH:
                if BOW > 1:
                    BOW //= 2
                if BOH > 1:
                    BOH //= 2
            else:
                if BOH > 1:
                    BOH //= 2
                if BOW > 1:
                    BOW //= 2
        return max(1, BOH), max(1, BOW)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, IC, H, W = x.shape
        OC = self._out_channels
        KH = self._kh
        KW = self._kw
        OH = H - KH + 1
        OW = W - KW + 1

        x = x.contiguous()
        weight = self.conv2d.weight.contiguous()      # (OC, IC, KH, KW)
        conv_bias = self.conv2d.bias.contiguous()     # (OC,)
        extra_bias = self.bias.contiguous()           # (OC, 1, 1)

        out = torch.empty((B, OC, OH, OW), device=x.device, dtype=x.dtype)

        BOH, BOW = self._pick_tiles(B, OC, OH, OW)
        gm = triton.cdiv(OH, BOH)
        gn = triton.cdiv(OW, BOW)
        bn_axis = B * OC

        DEGRAD = 3.141592653589793 / 180.0

        _fused_triu_deg2rad_conv_bias_kernel[(gm, gn, bn_axis)](
            x, weight, conv_bias, extra_bias, out,
            B, IC, OC,
            H, W, OH, OW,
            KH=KH, KW=KW,
            offset=self._offset,
            DEGRAD=DEGRAD,
            BOH=BOH, BOW=BOW,
        )
        return out
