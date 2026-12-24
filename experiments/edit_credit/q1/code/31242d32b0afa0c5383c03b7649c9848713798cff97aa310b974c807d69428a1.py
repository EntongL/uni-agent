import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv3d_triu_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, Cin, Cout,
    D, H, W,
    KD, KH, KW,
    OD, OH, OW,
    nOH_tiles, nOW_tiles,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # One program handles one (b, co, oh_tile, ow_tile) and loops over od.
    # For each od it computes a BLOCK_OH x BLOCK_OW tile of (oh, ow) output.
    pid = tl.program_id(0)
    # pid -> (b, co, oh_tile, ow_tile)
    owb = pid % nOW_tiles
    rem = pid // nOW_tiles
    ohb = rem % nOH_tiles
    rem = rem // nOH_tiles
    co = rem % Cout
    b = rem // Cout

    oh0 = ohb * BLOCK_OH
    ow0 = owb * BLOCK_OW

    oh_vec = oh0 + tl.arange(0, BLOCK_OH)
    ow_vec = ow0 + tl.arange(0, BLOCK_OW)

    # store mask for the (oh, ow) tile (independent of od)
    oh_ok = oh_vec < OH
    ow_ok = ow_vec < OW
    omask = oh_ok[:, None] & ow_ok[None, :]

    # triu mask on last two dims (OH, OW): keep ow >= oh
    triu_mask = ow_vec[None, :] >= oh_vec[:, None]

    # out base for (b, co)
    out_base = b * (Cout * OD * OH * OW) + co * (OD * OH * OW)

    for od in tl.range(0, OD):
        acc = tl.zeros((BLOCK_OH, BLOCK_OW), dtype=x_ptr.dtype.element_ty)
        for ci in tl.range(0, Cin):
            for kd in tl.range(0, KD):
                d = od + kd
                d_ok = (d >= 0) & (d < D)
                for kh in tl.range(0, KH):
                    h = oh_vec + kh
                    h_ok = (h >= 0) & (h < H)
                    for kw in tl.range(0, KW):
                        wcol = ow_vec + kw
                        w_ok = (wcol >= 0) & (wcol < W)
                        # 2D x block: rows h (BLOCK_OH), cols wcol (BLOCK_OW)
                        xoff = (b * Cin * D * H * W
                                + ci * D * H * W
                                + d * H * W
                                + h[:, None] * W
                                + wcol[None, :])
                        xmask = d_ok & h_ok[:, None] & w_ok[None, :]
                        xv = tl.load(x_ptr + xoff, mask=xmask, other=0.0)
                        woff = (co * Cin * KD * KH * KW
                                + ci * KD * KH * KW
                                + kd * KH * KW
                                + kh * KW
                                + kw)
                        wv = tl.load(w_ptr + woff)
                        acc += xv * wv
        if HAS_BIAS:
            bv = tl.load(bias_ptr + co)
            acc += bv
        # apply triu: zero the lower triangle (ow < oh)
        acc = tl.where(triu_mask, acc, 0.0)
        # store
        ooff = (out_base
                + od * OH * OW
                + oh_vec[:, None] * OW
                + ow_vec[None, :])
        tl.store(out_ptr + ooff, acc, mask=omask)


def _conv3d_triu_torch(x, weight, bias):
    y = F.conv3d(x, weight, bias, stride=1, padding=0, dilation=1)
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
        )
        if not canonical:
            return _conv3d_triu_torch(x, weight, bias)

        B, Cx, D, H, W = x.shape
        OD = D - KD + 1
        OH = H - KH + 1
        OW = W - KW + 1
        if OD <= 0 or OH <= 0 or OW <= 0:
            return _conv3d_triu_torch(x, weight, bias)

        out = torch.empty((B, Cout, OD, OH, OW), device=x.device, dtype=x.dtype)
        BLOCK_OH = 64
        BLOCK_OW = 64
        nOH_tiles = triton.cdiv(OH, BLOCK_OH)
        nOW_tiles = triton.cdiv(OW, BLOCK_OW)
        grid = (B * Cout * nOH_tiles * nOW_tiles,)
        _conv3d_triu_kernel[grid](
            x, weight, bias, out,
            B, Cin, Cout,
            D, H, W,
            KD, KH, KW,
            OD, OH, OW,
            nOH_tiles, nOW_tiles,
            BLOCK_OH=BLOCK_OH,
            BLOCK_OW=BLOCK_OW,
            HAS_BIAS=(bias is not None),
        )
        return out
