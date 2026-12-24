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
    IC: tl.constexpr, OC: tl.constexpr,
    H: tl.constexpr, W: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr,
    R: tl.constexpr,          # IC*KH*KW reduction length
    offset: tl.constexpr,
    DEGRAD: tl.constexpr,
    BOH: tl.constexpr, BOW: tl.constexpr,
):
    pid_m = tl.program_id(0)   # over OH tiles
    pid_n = tl.program_id(1)   # over OW tiles
    pid_bn = tl.program_id(2)  # over (B * OC)

    pid_b = pid_bn // OC
    pid_oc = pid_bn % OC

    oh_base = pid_m * BOH
    ow_base = pid_n * BOW

    oh_idx = oh_base + tl.arange(0, BOH)
    ow_idx = ow_base + tl.arange(0, BOW)

    oh_valid = (oh_idx < OH)[:, None]
    ow_valid = (ow_idx < OW)[None, :]
    out_valid = oh_valid & ow_valid

    acc = tl.zeros((BOH, BOW), dtype=Xp.dtype.element_ty)

    x_base = Xp + pid_b * (IC * H * W)
    w_base = Wp + pid_oc * (IC * KH * KW)

    # Fully unrolled reduction over (ic, kh, kw); R = IC*KH*KW taps.
    for r in tl.static_range(R):
        ic = r // (KH * KW)
        kx = r % (KH * KW)
        kh = kx // KW
        kw = kx % KW
        # input coords for this tap
        ih = oh_idx + kh          # (BOH,)
        iw = ow_idx + kw          # (BOW,)
        ptrs = x_base + ic * (H * W) + (ih[:, None]) * W + (iw[None, :])
        xv = tl.load(ptrs)
        triu_mask = (iw[None, :] >= (ih[:, None] + offset))
        xv = tl.where(triu_mask, xv, 0.0) * DEGRAD
        wval = tl.load(w_base + r)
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
        R = IC * KH * KW

        x = x.contiguous()
        weight = self.conv2d.weight.contiguous()      # (OC, IC, KH, KW)
        conv_bias = self.conv2d.bias.contiguous()     # (OC,)
        extra_bias = self.bias.contiguous().reshape(OC)

        out = torch.empty((B, OC, OH, OW), device=x.device, dtype=x.dtype)

        # Constant spatial tiles for the target footprint (OH=OW=254/252, B*OC=1024):
        # gm*gn*(B*OC) = 4*4*1024 = 16384 programs, comfortably under the 65535 coreDim cap.
        BOH = 64
        BOW = 64
        gm = (OH + BOH - 1) // BOH
        gn = (OW + BOW - 1) // BOW
        axis_bn = B * OC

        DEGRAD = 3.141592653589793 / 180.0

        _triu_deg2rad_conv_bias_kernel[(gm, gn, axis_bn)](
            x, weight, conv_bias, extra_bias, out,
            IC=IC, OC=OC,
            H=H, W=W,
            OH=OH, OW=OW,
            KH=KH, KW=KW,
            R=R,
            offset=self._offset,
            DEGRAD=DEGRAD,
            BOH=BOH, BOW=BOW,
        )
        return out
