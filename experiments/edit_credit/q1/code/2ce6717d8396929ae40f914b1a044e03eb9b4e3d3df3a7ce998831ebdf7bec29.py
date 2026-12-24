import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_acos_kernel(
    Xp, Wp, Op,
    B, IC, OC, IH, IW, OH, OW,
    stride_v, pad_v,
    NPROG,
    BLK: tl.constexpr,
):
    # Grid-stride over the flattened output space [B, OC, OH, OW].
    # ConvTranspose2d weight layout: [IC, OC, KH, KW] with KH=KW=3.
    # out[b,o,oh,ow] = sum_{c,kh,kw} acos(x[b,c,ih,iw]) * w[c,o,kh,kw]
    #   valid when oh = ih*stride - pad + kh  ->  ih = (oh + pad - kh)/stride
    #   iw = (ow + pad - kw)/stride, both must be integral and in-range.
    # The elementwise acos is applied in-kernel on the loaded activation.
    total = B * OC * OH * OW
    OHOW = OH * OW
    OCOHOW = OC * OHOW
    base = tl.program_id(0) * BLK
    step = NPROG * BLK

    for start in tl.range(base, total, step):
        offs = start + tl.arange(0, BLK)
        mask = offs < total

        b = offs // OCOHOW
        rem1 = offs % OCOHOW
        o = rem1 // OHOW
        rem2 = rem1 % OHOW
        oh = rem2 // OW
        ow = rem2 % OW

        acc = tl.zeros((BLK,), dtype=Xp.dtype.element_ty)

        for c in tl.range(0, IC):
            for kh in tl.range(0, 3):
                for kw in tl.range(0, 3):
                    num_h = oh + pad_v - kh
                    num_w = ow + pad_v - kw
                    ih = num_h // stride_v
                    iw = num_w // stride_v
                    ok = (num_h % stride_v == 0) & (num_w % stride_v == 0)
                    ok = ok & (ih >= 0) & (ih < IH) & (iw >= 0) & (iw < IW)
                    ok = ok & mask

                    xoff = ((b * IC + c) * IH + ih) * IW + iw
                    xv = tl.load(Xp + xoff, mask=ok, other=0.0)
                    xv = tl.math.acos(xv)

                    # w[c, o, kh, kw]  layout [IC, OC, 3, 3]  (o varies in tile)
                    woff = ((c * OC + o) * 3 + kh) * 3 + kw
                    wv = tl.load(Wp + woff, mask=mask, other=0.0)

                    acc += xv * wv

        optr = Op + offs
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
        x = x.contiguous()
        B, IC, IH, IW = x.shape
        OC = self.out_channels
        KH = self.kernel_size
        stride_v = self.stride
        pad_v = self.padding

        OH = (IH - 1) * stride_v + KH - 2 * pad_v + self.output_padding
        OW = (IW - 1) * stride_v + KH - 2 * pad_v + self.output_padding

        w = self.conv_transpose.weight.contiguous()  # [IC, OC, KH, KW]

        optr = torch.empty((B, OC, OH, OW), dtype=x.dtype, device=x.device)

        # Fixed grid of 256 programs; grid-stride loop covers the output space.
        # Keep NPROG * BLK <= 65535 to satisfy the Ascend coreDim limit.
        BLK = 128
        NPROG = 256
        grid = (NPROG,)
        _convT_acos_kernel[grid](
            x, w, optr,
            B, IC, OC, IH, IW, OH, OW,
            stride_v, pad_v,
            NPROG,
            BLK=BLK,
        )
        return optr
