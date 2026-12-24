import math

import torch
import triton
import triton.language as tl


@triton.jit
def _triu_deg2rad_conv_bias_kernel(
    Xp,            # (B, IC, H, W) input activations
    Wp,            # (OC, IC, KH, KW) conv weight
    CBp,           # (OC,) conv internal bias
    BP,            # (OC,) extra bias flattened (OC,1,1)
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
    pid_bn = tl.program_id(2)  # over (B * OC)

    pid_b = pid_bn // OC
    pid_oc = pid_bn % OC

    oh_idx = (pid_m * BOH) + tl.arange(0, BOH)
    ow_idx = (pid_n * BOW) + tl.arange(0, BOW)

    oh_valid = (oh_idx < OH)[:, None]
    ow_valid = (ow_idx < OW)[None, :]
    out_valid = oh_valid & ow_valid

    acc = tl.zeros((BOH, BOW), dtype=Xp.dtype.element_ty)

    x_base = Xp + pid_b * (IC * H * W)
    w_base = Wp + pid_oc * (IC * KH * KW)

    # Runtime (pipelined) reduction loops: keep only a few activation tiles live at a
    # time so the BiSheng uniform/local buffer stays in budget for the fat 64x64 tile.
    for ic in tl.range(0, IC):
        x_ic = x_base + ic * (H * W)
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                ih = oh_idx + kh          # (BOH,)
                iw = ow_idx + kw          # (BOW,)
                ptrs = x_ic + (ih[:, None]) * W + (iw[None, :])
                xv = tl.load(ptrs)
                triu_mask = (iw[None, :] >= (ih[:, None] + offset))
                xv = tl.where(triu_mask, xv, 0.0) * DEGRAD
                wval = tl.load(w_base + ic * (KH * KW) + kh * KW + kw)
                acc += wval * xv

    cb = tl.load(CBp + pid_oc)
    eb = tl.load(BP + pid_oc)
    acc += (cb + eb)

    optr = Op + ((pid_b * OC + pid_oc) * OH) * OW
    optr = optr + oh_idx[:, None] * OW + ow_idx[None, :]
    tl.store(optr, acc, mask=out_valid)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, bias_shape: tuple, offset: int = 0):
        super().__init__()
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kh = int(kernel_size[0])
        self._kw = int(kernel_size[1])
        self._offset = int(offset)
        self.conv2d = torch.nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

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
        extra_bias = self.bias.contiguous().reshape(OC)

        out = torch.empty((B, OC, OH, OW), device=x.device, dtype=x.dtype)

        # Constant spatial tiles for the target footprint (OH=254, OW=252, B*OC=1024):
        # gm*gn*(B*OC) = 4*4*1024 = 16384 programs, under the 65535 coreDim cap.
        BOH = 64
        BOW = 64
        gm = (OH + BOH - 1) // BOH
        gn = (OW + BOW - 1) // BOW
        axis_bn = B * OC

        DEGRAD = 3.141592653589793 / 180.0

        _triu_deg2rad_conv_bias_kernel[(gm, gn, axis_bn)](
            x, weight, conv_bias, extra_bias, out,
            B, IC, OC,
            H, W, OH, OW,
            KH=KH, KW=KW,
            offset=self._offset,
            DEGRAD=DEGRAD,
            BOH=BOH, BOW=BOW,
        )
        return out
