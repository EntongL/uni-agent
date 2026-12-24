import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ct2d_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    IC, OC, H, W, OH, OW, KH, KW,
    s0, s1, p0, p1,
):
    pid = tl.program_id(0)
    oc0 = (pid % 4) * 8
    rem = pid // 4
    ow0 = (rem % 20) * 16
    oh0 = (rem // 20) % 20
    b = rem // 20

    oh = oh0 + tl.arange(0, 16)
    ow = ow0 + tl.arange(0, 16)
    oc = oc0 + tl.arange(0, 8)
    ik = tl.arange(0, 64)
    kh = tl.arange(0, 4)
    kw = tl.arange(0, 4)

    HW = H * W
    OHW = OW * OH

    acc = tl.zeros((8, 256), dtype=x_ptr.dtype.element_ty)

    for i0 in range(0, IC, 64):
        ih = oh[:, None] * s0 - p0 + kh[None, :]
        iw = ow[:, None] * s1 - p1 + kw[None, :]
        valid = ((ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & (ik < IC))
        x2d = tl.load(x_ptr + b * (IC * HW) + (i0 + ik) * HW
                      + tl.where(valid, ih, 0) * W
                      + tl.where(valid, iw, 0),
                      mask=valid, other=0.0)
        w = tl.load(w_ptr + (i0 + ik)[None, :] * (OC * KH * KW)
                    + oc[:, None] * (KH * KW)
                    + kh[None, :, None] * KW
                    + kw[None, :, None])
        acc = acc + tl.dot(x2d, w)

    val = -acc
    if bias_ptr is not None:
        bias = tl.load(bias_ptr + oc)
        val = val + bias[None, :]
    out_idx = b * (OC * OHW) + oc[:, None] * OHW + oh[None, :] * OW + ow
    store_mask = (oh[None, :] < OH) & (ow < OW)[None, :]
    tl.store(out_ptr + out_idx, val, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, bias):
        super().__init__()
        if stride is None:
            stride = 1
        if padding is None:
            padding = 0
        if output_padding is None:
            output_padding = 0
        self._bias = bool(bias)
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=bias,
        )
        self._conv = self.conv_transpose

    def forward(self, x):
        conv = self._conv
        weight = conv.weight.data
        bias = conv.bias.data if self._bias else None
        N, IC, H, W = x.shape
        OC = weight.shape[0]
        KH = weight.shape[2]
        KW = weight.shape[3]
        s0 = conv.stride[0]
        s1 = conv.stride[1]
        p0 = conv.padding[0]
        p1 = conv.padding[1]
        op0 = conv.output_padding[0]
        op1 = conv.output_padding[1]
        OH = (H - 1) * s0 - 2 * p0 + KH + op0
        OW = (W - 1) * s1 - 2 * p1 + KW + op1
        device = x.device
        out = torch.empty((N, OC, OH, OW), device=device, dtype=x.dtype)

        w_t = weight.permute(1, 0, 2, 3).contiguous()  # [IC, OC, KH, KW]
        grid = (N * 20 * 20 * 4,)
        _ct2d_kernel[grid](
            x, w_t, bias, out,
            IC, OC, H, W, OH, OW, KH, KW,
            s0, s1, p0, p1,
        )
        return out
