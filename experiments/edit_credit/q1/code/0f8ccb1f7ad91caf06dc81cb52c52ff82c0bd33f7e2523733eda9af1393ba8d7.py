import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ct2d_bias_cumsum_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B,
    IC: tl.constexpr, OC: tl.constexpr,
    H, W, OH, OW,
    stride, pad, opad,
    NW: tl.constexpr,
):
    pid = tl.program_id(0)  # over B * OH
    b = pid // OH
    oh = pid % OH

    ow = tl.arange(0, NW)
    oc = tl.arange(0, OC)
    ow_mask = ow < OW
    oc_mask = oc < OC

    acc = tl.zeros((OC, NW), dtype=x_ptr.dtype.element_ty)

    for ic in tl.static_range(IC):
        for kh in tl.static_range(3):
            # oh = ih*stride + kh - pad  =>  ih = (oh - kh + pad) / stride
            numh = oh - kh + pad
            remh = numh % stride
            ihf = numh // stride
            ih_ok = (remh == 0) & (ihf >= 0) & (ihf < H)
            ih_safe = tl.where(ih_ok, ihf, 0)
            for kw in tl.static_range(3):
                numw = ow - kw + pad
                remw = numw % stride
                iw = numw // stride
                valid = ih_ok & (remw == 0) & (iw >= 0) & (iw < W) & ow_mask
                iw_safe = tl.where(valid, iw, 0)
                xv = tl.load(x_ptr + b * IC * H * W + ic * H * W + ih_safe * W + iw_safe,
                             mask=valid, other=0.0)
                # weight layout [IC, OC, KH, KW]
                wv = tl.load(w_ptr + ic * OC * 3 * 3 + oc * 3 * 3 + kh * 3 + kw,
                             mask=oc_mask, other=0.0)
                acc += tl.where(oc_mask[:, None] & valid[None, :],
                                wv[:, None] * xv[None, :], 0.0)

    bv = tl.load(bias_ptr + oc, mask=oc_mask, other=0.0)
    acc += bv[:, None]

    csum = tl.cumsum(acc, axis=0)

    out_off = b * OC * OH * OW + oc[:, None] * OH * OW + oh * OW + ow[None, :]
    m = oc_mask[:, None] & ow_mask[None, :]
    tl.store(out_ptr + out_off, csum, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, output_padding=output_padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x):
        B, IC, H, W = x.shape
        OC = self.out_channels
        stride = self.stride
        pad = self.padding
        opad = self.output_padding
        KH = KW = self.kernel_size
        OH = (H - 1) * stride - 2 * pad + KH + opad
        OW = (W - 1) * stride - 2 * pad + KW + opad

        NW = triton.next_power_of_2(OW)

        out = torch.empty((B, OC, OH, OW), device=x.device, dtype=x.dtype)

        w = self.conv_transpose.weight.contiguous()
        bias = self.bias.contiguous()

        grid = (B * OH,)
        _ct2d_bias_cumsum_kernel[grid](
            x, w, bias, out,
            B,
            IC, OC,
            H, W, OH, OW,
            stride, pad, opad,
            NW,
        )
        return out
