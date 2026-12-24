import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv3d_triu_kernel(
    x_ptr, w_ptr, out_ptr,
    B, C, D, H, W,
    KD, KH, KW,
    OD, OH, OW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    OWB = tl.cdiv(OW, BLOCK_W)
    OHB = tl.cdiv(OH, BLOCK_H)
    b = pid // (C * OD * OHB * OWB)
    rem = pid % (C * OD * OHB * OWB)
    c = rem // (OD * OHB * OWB)
    rem = rem % (OD * OHB * OWB)
    od = rem // (OHB * OWB)
    rem = rem % (OHB * OWB)
    ohb = rem // OWB
    owb = rem % OWB

    h0 = ohb * BLOCK_H
    w0 = owb * BLOCK_W
    h = h0 + tl.arange(0, BLOCK_H)
    w = w0 + tl.arange(0, BLOCK_W)
    hmask = h < OH
    wmask = w < OW
    valid = hmask & wmask

    # 1-D index vectors for the two tile axes.
    h1 = tl.arange(0, BLOCK_H)
    w1 = tl.arange(0, BLOCK_W)
    # 2-D index matrices (explicit, no rank-mismatch broadcast).
    h2 = h1[:, None]
    w2 = w1[None, :]

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    for kd in tl.range(0, KD):
        xd = od + kd
        for kh in tl.range(0, KH):
            xh = od + kh
            for kw in tl.range(0, KW):
                xw = od + kw
                for ic in tl.range(0, C):
                    xb = b * C * D * H * W + ic * D * H * W
                    xrow = xb + xd * H * W + xh * W + xw
                    xh_ok = (xh >= 0) & (xh < H)
                    xw_ok = (xw >= 0) & (xw < W)
                    xmask = (h2 < H) & (w2 < W) & xh_ok & xw_ok
                    xv = tl.load(x_ptr + xrow + h2 * W + w2, mask=xmask, other=0.0)
                    wrow = c * KD * KH * KW * C + kd * KH * KW * C + kh * KW * C + kw * C + ic
                    # Load the weight as a 1 x BLOCK_W row vector so the
                    # multiply with the 2-D tile is elementwise (no broadcast).
                    wv = tl.load(w_ptr + wrow + w2)
                    acc += xv * wv

    # torch.triu(x, diagonal=0) on the last two dims (H, W): keep h >= w.
    acc = tl.where(h2 >= w2, acc, 0.0)

    orow = b * C * OD * OH * OW + c * OD * OH * OW + od * OH * OW + h2 * OW + w2
    tl.store(out_ptr + orow, acc, mask=valid)


def _conv3d_triu_torch(x, weight, bias, KD, KH, KW):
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
        C = self._in_channels
        Cw = weight.shape[1]
        KDw, KHw, KWw = weight.shape[2], weight.shape[3], weight.shape[4]
        canonical = (
            self._stride == 1 and self._padding == 0 and self._dilation == 1
            and KD == KDw and KH == KHw and KW == KWw and C == Cw
        )
        if not canonical:
            return _conv3d_triu_torch(x, weight, bias, KD, KH, KW)

        B, Cx, D, H, W = x.shape
        OD = D - KD + 1
        OH = H - KH + 1
        OW = W - KW + 1
        if OD <= 0 or OH <= 0 or OW <= 0:
            return _conv3d_triu_torch(x, weight, bias, KD, KH, KW)

        out = torch.empty((B, C, OD, OH, OW), device=x.device, dtype=x.dtype)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (B * C * OD * triton.cdiv(OH, BLOCK_H) * triton.cdiv(OW, BLOCK_W),)
        _conv3d_triu_kernel[grid](
            x, weight, out,
            B, C, D, H, W,
            KD, KH, KW,
            OD, OH, OW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        if bias is not None:
            out += bias.view(1, C, 1, 1, 1)
        return out
