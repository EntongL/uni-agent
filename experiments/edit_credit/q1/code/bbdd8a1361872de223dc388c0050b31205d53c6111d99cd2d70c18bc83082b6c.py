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
    pid_oc = tl.program_id(2)  # over OC
    pid_b = tl.program_id(3)   # over B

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


def _next_pow2_geq(x: int) -> int:
    n = 1
    while n < x:
        n *= 2
    return n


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

        # choose tile sizes
        BOH = 16
        BOW = 32
        # ensure tile does not overshoot causing weirdness; masks handle tails
        grid_m = triton.cdiv(OH, BOH)
        grid_n = triton.cdiv(OW, BOW)

        DEGRAD = 3.141592653589793 / 180.0

        _fused_triu_deg2rad_conv_bias_kernel[(grid_m, grid_n, OC, B)](
            x, weight, conv_bias, extra_bias, out,
            B, IC, OC,
            H, W, OH, OW,
            KH=KH, KW=KW,
            offset=self._offset,
            DEGRAD=DEGRAD,
            BOH=BOH, BOW=BOW,
        )
        return out
