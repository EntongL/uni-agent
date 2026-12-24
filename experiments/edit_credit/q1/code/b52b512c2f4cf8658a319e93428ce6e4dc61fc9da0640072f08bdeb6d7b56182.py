import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv3d_triu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, Cin, Cout,
    D, H, W,
    KD, KH, KW,
    OD, OH, OW,
    nOH_tiles, nOW_tiles,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
):
    # out[b, co, od, oh, ow] = bias[co] + sum_{ci,kd,kh,kw}
    #     x[b, ci, od+kd, oh+kh, ow+kw] * w[co, ci, kd, kh, kw]
    # then triu on the last two dims: out[..., oh, ow] = 0 if ow < oh.
    # One program handles one (b, co, od, oh_tile, ow_tile).
    pid = tl.program_id(0)
    owb = pid % nOW_tiles
    rem = pid // nOW_tiles
    ohb = rem % nOH_tiles
    rem = rem // nOH_tiles
    od = rem % OD
    rem = rem // OD
    co = rem % Cout
    b = rem // Cout

    oh0 = ohb * BLOCK_OH
    ow0 = owb * BLOCK_OW
    oh_vec = oh0 + tl.arange(0, BLOCK_OH)
    ow_vec = ow0 + tl.arange(0, BLOCK_OW)

    oh_ok = oh_vec < OH
    ow_ok = ow_vec < OW
    omask = oh_ok[:, None] & ow_ok[None, :]
    triu_mask = ow_vec[None, :] >= oh_vec[:, None]

    acc = tl.zeros((BLOCK_OH, BLOCK_OW), dtype=x_ptr.dtype.element_ty)
    for ci in tl.range(0, Cin):
        for kd in tl.range(0, KD):
            for kh in tl.range(0, KH):
                for kw in tl.range(0, KW):
                    # x[b, ci, od+kd, oh+kh, ow+kw]
                    xoff = (b * Cin + ci) * (D * H * W) \
                        + (od + kd) * (H * W) \
                        + (oh_vec[:, None] + kh) * W \
                        + (ow_vec[None, :] + kw)
                    xv = tl.load(x_ptr + xoff, mask=omask, other=0.0)
                    # w[co, ci, kd, kh, kw]
                    woff = ((co * Cin + ci) * KD + kd) * (KH * KW) + kh * KW + kw
                    wv = tl.load(w_ptr + woff)
                    acc += xv * wv

    bval = tl.load(b_ptr + co)
    acc += bval
    outv = tl.where(triu_mask, acc, 0.0)

    off = (b * Cout + co) * (OD * OH * OW) + od * (OH * OW) \
        + oh_vec[:, None] * OW + ow_vec[None, :]
    tl.store(out_ptr + off, outv, mask=omask)


def _triu_torch(y):
    return torch.triu(y, diagonal=0)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv3d = nn.Conv3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = tuple(kernel_size)
        self._stride = stride
        self._padding = padding
        self._dilation = dilation
        self._bias = bias

    def forward(self, x):
        conv = self.conv3d
        weight = conv.weight
        bias = conv.bias
        KD, KH, KW = self._kernel_size
        Cin = self._in_channels
        Cout = self._out_channels
        KDw, KHw, KWw = weight.shape[2], weight.shape[3], weight.shape[4]
        Cw = weight.shape[1]
        canonical = (
            self._stride == 1 and self._padding == 0 and self._dilation == 1
            and KD == KDw and KH == KHw and KW == KWw and Cin == Cw
            and self._bias
        )
        if not canonical:
            y = F.conv3d(x, weight, bias, stride=self._stride,
                        padding=self._padding, dilation=self._dilation)
            return _triu_torch(y)

        B, Cx, D, H, W = x.shape
        OD = D - KD + 1
        OH = H - KH + 1
        OW = W - KW + 1
        if OD <= 0 or OH <= 0 or OW <= 0:
            y = F.conv3d(x, weight, bias)
            return _triu_torch(y)

        out = torch.empty((B, Cout, OD, OH, OW), device=x.device, dtype=x.dtype)
        BLOCK_OH = 64
        BLOCK_OW = 64
        nOH_tiles = triton.cdiv(OH, BLOCK_OH)
        nOW_tiles = triton.cdiv(OW, BLOCK_OW)
        grid = (B * Cout * OD * nOH_tiles * nOW_tiles,)
        _conv3d_triu_kernel[grid](
            x, weight, bias, out,
            B, Cin, Cout,
            D, H, W,
            KD, KH, KW,
            OD, OH, OW,
            nOH_tiles, nOW_tiles,
            BLOCK_OH=BLOCK_OH,
            BLOCK_OW=BLOCK_OW,
        )
        return out
