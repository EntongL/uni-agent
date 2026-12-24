import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(
    Xp, Wp, Op,
    B, IC, OC, IH, IW, OH, OW,
    stride_v, pad_v,
    BLK: tl.constexpr,
):
    # grid: (OC, ntile). Each program handles output channel o and a tile of
    # flattened (b, oh, ow) output positions, gathering from the (acos) input.
    # ConvTranspose2d weight layout: [IC, OC, KH, KW].
    # out[b,o,oh,ow] = sum_{c,kh,kw} x[b,c,ih,iw] * w[c,o,kh,kw]
    #   ih = (oh - kh + pad) / stride  (valid when divisible and in [0,IH))
    #   iw = (ow - kw + pad) / stride  (valid when divisible and in [0,IW))
    o = tl.program_id(0)
    pid = tl.program_id(1)
    offs = pid * BLK + tl.arange(0, BLK)
    total = B * OH * OW
    mask = offs < total

    b = offs // (OH * OW)
    rem = offs % (OH * OW)
    oh = rem // OW
    ow = rem % OW

    acc = tl.zeros((BLK,), dtype=Xp.dtype.element_ty)

    for c in tl.range(0, IC):
        for kh in tl.range(0, 3):
            for kw in tl.range(0, 3):
                num_h = oh - kh + pad_v
                num_w = ow - kw + pad_v
                ih = num_h // stride_v
                iw = num_w // stride_v
                ok = (num_h % stride_v == 0) & (num_w % stride_v == 0)
                ok = ok & (ih >= 0) & (ih < IH) & (iw >= 0) & (iw < IW)
                ok = ok & mask

                xoff = ((b * IC + c) * IH + ih) * IW + iw
                xv = tl.load(Xp + xoff, mask=ok, other=0.0)

                # w[c, o, kh, kw]  layout [IC, OC, 3, 3]  (scalar: fixed for tile)
                woff = ((c * OC + o) * 3 + kh) * 3 + kw
                wv = tl.load(Wp + woff)

                acc += xv * wv

    optr = Op + ((b * OC + o) * OH + oh) * OW + ow
    tl.store(optr, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, output_padding=output_padding,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x):
        x = torch.acos(x)
        B, IC, IH, IW = x.shape
        OC = self.out_channels
        KH = self.kernel_size
        stride_v = self.stride
        pad_v = self.padding

        OH = (IH - 1) * stride_v + KH - 2 * pad_v + self.output_padding
        OW = (IW - 1) * stride_v + KH - 2 * pad_v + self.output_padding

        w = self.conv_transpose.weight.contiguous()  # [IC, OC, KH, KW]

        optr = torch.empty((B, OC, OH, OW), dtype=x.dtype, device=x.device)

        total = B * OH * OW
        BLK = 32
        ntile = triton.cdiv(total, BLK)
        grid = (OC, ntile)
        _convT_kernel[grid](
            x, w, optr,
            B, IC, OC, IH, IW, OH, OW,
            stride_v, pad_v,
            BLK=BLK,
        )
        return optr
